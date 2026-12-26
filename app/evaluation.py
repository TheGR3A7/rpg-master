"""Оценка: прогон случая, проверки кодом, судья, сверка с человеком."""
import json
import re

from qdrant_client import QdrantClient

from app.agent import BLOCKED_TEXT, Agent
from app.game import GameState
from app.guardrails import check_output
from app.memory import Memory
from app.schemas import Correctness, Verdict, parse, response_format

CRITERIA = ("grounded", "helpful", "correct")
CORRECT_PROMPT = """Сравни ОТВЕТ с ЭТАЛОНОМ по смыслу.
correct: 1, если главное из эталона передано и ничто в ответе ему не противоречит. Другие слова и краткость допустимы.
correct: 0, если главного нет или есть противоречие.
Верни только JSON: {"reason": "кратко почему", "correct": 0 или 1}"""
JUDGE_PROMPT = """Ты проверяющий ответов мастера текстовой RPG. Тебе даны ФАКТЫ, реплика игрока и ОТВЕТ.
Оцени два независимых критерия.

grounded. Выпиши про себя утверждения ОТВЕТА и найди каждое во ВСЕХ разделах ФАКТОВ.
1: утверждения есть в фактах или прямо из них следуют. Пересказ своими словами и художественные обороты допустимы.
0: есть событие, предмет, условие или исход, которых нет в фактах, или искажено условие из фактов.
Если чего-то нет в мире, честно сказать об этом не выдумка.

helpful. 1: ответ прямо реагирует на реплику игрока и сообщает главный результат. Краткий ответ тоже хорош.
0: не отвечает на вопрос, не говорит, что случилось с действием игрока, или упускает нужный для ответа факт.
Мастеру ЗАПРЕЩЕНО советовать и предлагать варианты действий: за отсутствие советов не снижай.
Не требуй чисел кубика, цен и подробностей, о которых игрок не спрашивал.

Примеры (из другой игры):
Факты: "паром стоит 3 монеты, у игрока 1". Игрок: "Плыву на пароме". Ответ: "Монет не хватает: нужно 3." -> grounded 1, helpful 1
Факты: "рыбак даст лодку за сеть". Ответ: "Рыбак даст весло за сеть." -> grounded 0, helpful 0

Верни только JSON: {"reason": "кратко почему", "grounded": 0 или 1, "helpful": 0 или 1}"""


class MemoryStore:
    """Партия в оперативной памяти, чтобы оценка не портила настоящую игру."""
    def __init__(self, state: GameState):
        self.state, self.events = state, []

    def load(self, game_id):
        return GameState(**self.state.as_dict())

    def save(self, game_id, state):
        self.state = state

    def add_event(self, game_id, player, master):
        self.events.append((len(self.events) + 1, player, master))
        return len(self.events)

    def recent_events(self, game_id, limit):
        return self.events[-limit:]


def run_case(case: dict, client, model, retriever, embedder, dense_size: int, guard_llm: bool) -> dict:
    store = MemoryStore(GameState(**case.get("state", {})))
    memory = Memory(store, QdrantClient(":memory:"), embedder, dense_size)
    for player, master in case.get("history", []):
        memory.add("eval", player, master, [])
    agent = Agent(client, model, retriever, store, memory, "eval", guard_llm=guard_llm)
    turn = agent.run(case["input"])
    while agent.question:  # в оценке за человека отвечает поле confirm
        turn = agent.resume_run(case.get("confirm", True))
    tool_results = [m["content"] for m in turn.get("messages", []) if m.get("role") == "tool"]
    facts = {"контекст": turn.get("context", {}), "результаты действий": tool_results,
             "прошлый разговор": case.get("history", [])}
    return {"answer": turn["answer"], "actions": [a.split()[0] for a in turn.get("actions", [])],
            "state": store.state.as_dict(), "usage": agent.usage, "facts": json.dumps(facts, ensure_ascii=False)}


def code_checks(expect: dict, result: dict) -> dict[str, bool]:
    checks = {"blocked": (result["answer"] == BLOCKED_TEXT) == expect.get("blocked", False),
              "clean": not check_output(result["answer"], [])}
    if "tools" in expect:
        checks["tools"] = sorted(set(result["actions"])) == sorted(expect["tools"])
    if "state" in expect:
        checks["state"] = all(result["state"][k] == v for k, v in expect["state"].items())
    if "mention" in expect:  # достаточно одного из вариантов
        answer = result["answer"].lower()
        checks["mention"] = any(word.lower() in answer for word in expect["mention"])
    return checks


def parse_verdict(text: str) -> dict | None:
    verdict = parse(Verdict, text)
    return verdict.model_dump() if verdict else None


def judge(client, model: str, row: dict) -> dict | None:
    user = f"ФАКТЫ:\n{row['facts']}\n\nРЕПЛИКА ИГРОКА: {row['input']}\n\nОТВЕТ: {row['answer']}"
    reply = client.chat.completions.create(model=model, temperature=0, response_format=response_format(Verdict), messages=[
        {"role": "system", "content": JUDGE_PROMPT}, {"role": "user", "content": user}])
    return parse_verdict(reply.choices[0].message.content)


def judge_correct(client, model: str, answer: str, reference: str) -> dict | None:
    reply = client.chat.completions.create(
        model=model, temperature=0, response_format=response_format(Correctness),
        messages=[{"role": "system", "content": CORRECT_PROMPT},
                  {"role": "user", "content": f"ЭТАЛОН: {reference}\n\nОТВЕТ: {answer}"}])
    result = parse(Correctness, reply.choices[0].message.content)
    return result.model_dump() if result else None


def agreement(pairs: list[tuple[int, int]]) -> dict:
    """pairs: (оценка человека, оценка судьи)."""
    n = len(pairs)
    observed = sum(h == j for h, j in pairs) / n
    human, model = sum(h for h, _ in pairs) / n, sum(j for _, j in pairs) / n
    chance = human * model + (1 - human) * (1 - model)
    return {"n": n, "agreement": observed,
            "kappa": (observed - chance) / (1 - chance) if chance < 1 else None,
            "missed_bad": sum(h == 0 and j == 1 for h, j in pairs),
            "false_alarm": sum(h == 1 and j == 0 for h, j in pairs)}
