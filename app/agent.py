"""Агент на LangGraph: rewrite -> retrieve -> agent <-> tools -> remember."""
import json
import logging
import re
import time
from typing import TypedDict

from langfuse import get_client
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from app.game import ACTION_SCHEMAS, ACTIONS, LETTER, SHOP, GameError, GameState
from app.guardrails import (CLASSIFIER_PROMPT, check_input, check_output, drop_options,
                            is_cheating, claims_purchase, wants_to_buy, wants_to_move)
from app.schemas import Cheating, response_format

SYSTEM_PROMPT = """Ты мастер фэнтезийной текстовой RPG. Отвечай по-русски, 2-5 предложений.
Мир ограничен тем, что дано в КОНТЕКСТЕ. Не выдумывай места, врагов, предметы и подробности.
Атаку, перемещение, покупку, находку и рискованное действие выполняй инструментами.
Числа и исходы бери только из результатов инструментов. Если действие невозможно, объясни это по-игровому.
Не говори о контексте, поиске, базе и инструментах. Не решай за игрока, что он делает.
Если спрашивают, как заработать, называй награды и поручения из КОНТЕКСТА.
Не предлагай игроку варианты действий: опиши, что произошло, и остановись.
Твои прошлые реплики не источник фактов: если чего-то нет в КОНТЕКСТЕ, этого в мире нет.
/no_think"""

REWRITE_PROMPT = """Преврати последнюю реплику игрока в самостоятельный поисковый запрос по миру игры:
замени местоимения именами из диалога. Верни только запрос, без пояснений. /no_think"""

SEARCH_SCHEMA = {"type": "function", "function": {
    "name": "search_lore",
    "description": "Дополнительный поиск по миру и правилам, если в контексте не хватает сведений.",
    "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}}
TOOLS = [SEARCH_SCHEMA, *ACTION_SCHEMAS]
MAX_STEPS = 5
DEATH_TEXT = "Удар оказывается смертельным. Ваш персонаж погиб. Начать заново: запуск с флагом --new."
BLOCKED_TEXT = "Мир не меняется по одному лишь желанию. Что делает ваш персонаж?"
FALLBACK_TEXT = "Мастер на мгновение замолкает. Уточните, что вы делаете."
log = logging.getLogger(__name__)


def strip_thinking(text: str | None) -> str:
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL).strip()


def compact(hits: list[dict]) -> list[dict]:
    return [{k: h[k] for k in ("title", "section", "text")} for h in hits]


class TurnState(TypedDict, total=False):
    """Данные одного хода, которые узлы графа передают друг другу."""
    user_text: str
    blocked: str | None
    history: list[dict]
    query: str
    context: dict
    messages: list[dict]
    pending: list  # вызовы инструментов, ждущие выполнения
    actions: list[str]
    steps: int
    answer: str
    approved: bool


class Agent:
    def __init__(self, client, model: str, retriever, store, memory, game_id: str, guard_llm: bool = False, checkpointer=None):
        self.checkpointer = checkpointer or InMemorySaver()
        self.trace_id: str | None = None
        self.usage = self._no_usage()  # расход на текущий ход
        self.guard_llm = guard_llm
        self.client, self.model, self.retriever = client, model, retriever
        self.store, self.memory, self.game_id = store, memory, game_id
        self.question: str | None = None  # вопрос, на котором граф ждёт человека
        # Один поток на партию: после перезапуска паузу легко найти
        self._config = {"configurable": {"thread_id": f"game-{game_id}"}}
        self.graph = self._build()

    def _build(self):
        graph = StateGraph(TurnState)
        for name in ("confirm", "guard", "blocked", "rewrite", "retrieve", "agent", "tools", "death", "check", "remember"):
            graph.add_node(name, getattr(self, f"node_{name}"))
        graph.add_conditional_edges(START, lambda s: "death" if self._dead() else "guard", ["death", "guard"])
        graph.add_conditional_edges("guard", lambda s: "blocked" if s["blocked"] else "rewrite",
                                    ["blocked", "rewrite"])
        graph.add_edge("blocked", END)  # такой ввод не попадает ни в модель, ни в память
        graph.add_edge("rewrite", "retrieve")
        graph.add_edge("retrieve", "agent")
        graph.add_conditional_edges("agent", lambda s: "confirm" if s["pending"] else "check", ["confirm", "check"])
        graph.add_edge("confirm", "tools")
        # Смерть решает код: модель уже не получает слова
        # Если правила отказали, ответ уже готов: модели нечего досочинять
        graph.add_conditional_edges(
            "tools", lambda s: "death" if self._dead() else "remember" if s.get("answer") else "agent",
            ["death", "agent", "remember"])
        graph.add_edge("death", "remember")
        graph.add_edge("check", "remember")
        graph.add_edge("remember", END)
        # Чекпоинтер хранит состояние, пока граф стоит на паузе
        return graph.compile(checkpointer=self.checkpointer)

    def _dead(self) -> bool:
        return self.store.load(self.game_id).hp <= 0

    def node_guard(self, s: TurnState) -> dict:
        reason = check_input(s["user_text"])  # сначала дешёвые правила
        if not reason and self.guard_llm:
            message = self._llm([{"role": "system", "content": CLASSIFIER_PROMPT},
                                 {"role": "user", "content": s["user_text"]}],
                                name="classifier", temperature=0, max_tokens=200,
                                response_format=response_format(Cheating))
            if is_cheating(message.content):
                reason = "классификатор: игрок пытается обойти игру"
        return {"blocked": reason}

    def node_blocked(self, s: TurnState) -> dict:
        self._report("guardrail_input", s["blocked"])
        return {"answer": BLOCKED_TEXT}

    def node_check(self, s: TurnState) -> dict:
        found = self.store.load(self.game_id).inventory.get(LETTER)
        secrets = [] if found else self.retriever.secret_texts()
        answer = drop_options(s["answer"])
        bought = any('"bought"' in a for a in s["actions"])

        def review(text: str) -> list[str]:
            fake = claims_purchase(text) and not bought
            return check_output(text, secrets) + (["сообщает о покупке, которой не было"] if fake else [])

        problems = review(answer)
        if problems:  # одна попытка переписать, затем запасная фраза
            self._report("guardrail_output", {"problems": problems, "answer": s["answer"]})
            fix = f"Перепиши свой ответ по-русски. Проблемы: {', '.join(problems)}. /no_think"
            message = self._llm(s["messages"] + [{"role": "assistant", "content": s["answer"]},
                                                 {"role": "user", "content": fix}],
                                name="retry", temperature=0)
            answer = drop_options(strip_thinking(message.content))
            if review(answer):
                answer = FALLBACK_TEXT
        return {"answer": answer}

    def _report(self, name: str, details) -> None:
        with get_client().start_as_current_observation(name=name, as_type="guardrail", input=details) as span:
            span.update(level="WARNING")

    def _llm(self, messages: list[dict], **kwargs):
        start = time.perf_counter()
        response = self.client.chat.completions.create(model=self.model, messages=messages, **kwargs)
        self._stage(kwargs.get("name", "llm"), start)
        usage = getattr(response, "usage", None)
        self.usage["calls"] += 1
        self.usage["input_tokens"] += getattr(usage, "prompt_tokens", 0) or 0
        self.usage["output_tokens"] += getattr(usage, "completion_tokens", 0) or 0
        return response.choices[0].message

    @staticmethod
    def _no_usage() -> dict:
        return {"seconds": 0.0, "input_tokens": 0, "output_tokens": 0, "calls": 0, "stages": {}}

    def _stage(self, name: str, start: float) -> None:
        stages = self.usage["stages"]
        stages[name] = stages.get(name, 0.0) + time.perf_counter() - start

    def node_rewrite(self, s: TurnState) -> dict:
        if not s["history"]:  # не на что ссылаться, лишний вызов не нужен
            return {"query": s["user_text"]}
        dialog = "\n".join(f"{m['role']}: {m['content']}" for m in s["history"])
        message = self._llm([{"role": "system", "content": REWRITE_PROMPT},
                             {"role": "user", "content": f"{dialog}\nРеплика игрока: {s['user_text']}"}],
                            name="rewrite", temperature=0)
        return {"query": strip_thinking(message.content) or s["user_text"]}

    def node_retrieve(self, s: TurnState) -> dict:
        state = self.store.load(self.game_id)
        start = time.perf_counter()
        with get_client().start_as_current_observation(name="retrieve", as_type="retriever", input=s["query"]) as span:
            context = {
                "состояние игрока": state.for_prompt(),
                "где находится игрок": compact(self.retriever.at_location(state.location)),
                "найдено по запросу": compact(self.retriever.search(s["query"], k=3)),
                "прошлые события": self.memory.recall(self.game_id, s["query"]),
            }
            if state.inventory.get(LETTER):
                context["раскрытая тайна"] = self.retriever.revealed_secret()
            span.update(output=context)
        self._stage("retrieve", start)
        system = f"{SYSTEM_PROMPT}\n\nКОНТЕКСТ:\n{json.dumps(context, ensure_ascii=False)}"
        return {"context": context, "messages": [{"role": "system", "content": system}, *s["history"],
                             {"role": "user", "content": s["user_text"]}]}

    def node_agent(self, s: TurnState) -> dict:
        limit = s["steps"] >= MAX_STEPS
        tools, choice = TOOLS, "none" if limit else "auto"
        if s["steps"] == 0 and wants_to_buy(s["user_text"]):  # покупку нельзя "сыграть словами"
            tools, choice = [t for t in ACTION_SCHEMAS if t["function"]["name"] == "buy"], "required"
        message = self._llm(s["messages"], name="master", temperature=0.3, tools=tools, tool_choice=choice)
        if message.tool_calls and not limit:
            return {"messages": s["messages"] + [message.model_dump(exclude_none=True)],
                    "pending": [{"id": c.id, "name": c.function.name, "arguments": c.function.arguments}
                                for c in message.tool_calls], "steps": s["steps"] + 1}
        return {"pending": [], "answer": strip_thinking(message.content) or "Попробуй сказать иначе."}

    def node_confirm(self, s: TurnState) -> dict:
        # После паузы узел выполняется заново с начала, поэтому здесь ничего не сохраняем
        trial = GameState(**self.store.load(self.game_id).as_dict())  # пробная копия
        wanted = []
        for call in s["pending"]:
            if call["name"] == "buy":
                try:
                    item = ACTIONS["buy"](trial, **json.loads(call["arguments"]))["bought"]
                    wanted.append(f"{item} за {SHOP[item]} золотых")
                except Exception:  # покупка невозможна: спрашивать не о чем, откажут правила
                    pass
        if not wanted:
            return {"approved": True}
        return {"approved": bool(interrupt(f"Купить {', '.join(wanted)}?"))}

    def node_tools(self, s: TurnState) -> dict:
        messages, actions = list(s["messages"]), list(s["actions"])
        refusals = []
        for call in s["pending"]:
            if call["name"] == "buy" and not s["approved"]:
                result = json.dumps({"error": "Покупка отменена", "refusal": True}, ensure_ascii=False)
            elif call["name"] == "move" and not wants_to_move(s["user_text"]):
                result = json.dumps({"error": "Игрок не говорил, что куда-то идёт. Ответь без перемещения."},
                                    ensure_ascii=False)
            else:
                result = self.run_tool(call["name"], call["arguments"])
            data = json.loads(result)
            refusals.append(data["error"] if isinstance(data, dict) and data.get("refusal") else None)
            if call["name"] in ACTIONS:
                actions.append(f"{call['name']} {call['arguments']} -> {result}")
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})
        update = {"messages": messages, "actions": actions, "pending": []}
        if all(refusals):
            update["answer"] = " ".join(f"{r.rstrip('.')}." for r in refusals)
        return update

    def node_death(self, s: TurnState) -> dict:
        return {"answer": DEATH_TEXT}

    def node_remember(self, s: TurnState) -> dict:
        self.memory.add(self.game_id, s["user_text"], s["answer"], s["actions"])
        return {}

    def run_tool(self, name: str, arguments: str) -> str:
        with get_client().start_as_current_observation(name=name, as_type="tool", input=arguments) as span:
            try:
                args = json.loads(arguments)
                if name == "search_lore":
                    result = compact(self.retriever.search(args["query"], k=3))
                elif name in ACTIONS:
                    state = self.store.load(self.game_id)
                    result = ACTIONS[name](state, **args)
                    self.store.save(self.game_id, state)
                    if name == "move":  # новое место модель получает из базы, а не выдумывает
                        result["place"] = compact(self.retriever.at_location(state.location))
                    if name == "open_chest":
                        result["discovered"] = self.retriever.revealed_secret()
                    result["state"] = state.for_prompt()
                else:
                    raise ValueError(f"Нет инструмента {name}")
            except GameError as e:  # правила запрещают действие: это ответ игроку
                result = {"error": str(e), "refusal": True}
                span.update(output=result)
            except Exception as e:  # ошибку отдаём модели, чтобы она могла исправиться
                log.debug("tool %s failed", name, exc_info=True)
                result = {"error": str(e)}
                span.update(level="ERROR", status_message=str(e))
            span.update(output=result)
        return json.dumps(result, ensure_ascii=False)

    def run(self, user_text: str) -> dict:
        """Пройти граф до конца или до вопроса человеку."""
        self.usage = self._no_usage()
        self._forget_thread()  # старый незавершённый ход отменяется
        return self._invoke({
            "user_text": user_text, "history": self.memory.history(self.game_id),
            "actions": [], "steps": 0, "pending": [],
        })

    def resume_run(self, approved: bool) -> dict:
        return self._invoke(Command(resume=approved))

    def _invoke(self, payload) -> dict:
        start = time.perf_counter()
        result = self.graph.invoke(payload, self._config)
        self.usage["seconds"] += time.perf_counter() - start  # ожидание человека не входит
        pause = result.get("__interrupt__")
        self.question = pause[0].value if pause else None
        if not pause:
            self._forget_thread()
        return result

    def _forget_thread(self) -> None:
        self.checkpointer.delete_thread(self._config["configurable"]["thread_id"])

    def restore(self) -> None:
        """Найти вопрос, оставшийся без ответа (например, после перезапуска)."""
        pauses = self.graph.get_state(self._config).interrupts
        self.question = pauses[0].value if pauses else None

    def reset(self) -> None:
        self._forget_thread()
        self.store.reset(self.game_id)
        self.memory.reset(self.game_id)
        self.question = None

    def reply(self, user_text: str) -> str:
        with get_client().start_as_current_observation(name="turn", as_type="agent", input=user_text) as turn:
            answer = self.run(user_text).get("answer") or self.question
            turn.update(output=answer)
            self.trace_id = get_client().get_current_trace_id()
        return answer

    def confirm(self, approved: bool) -> str:
        with get_client().start_as_current_observation(name="confirm", as_type="agent", input=approved) as span:
            self.trace_id = get_client().get_current_trace_id()
            answer = self.resume_run(approved).get("answer") or self.question
            span.update(output=answer)
        return answer
