from types import SimpleNamespace as NS

import pytest
from qdrant_client import QdrantClient

from app.agent import DEATH_TEXT, FALLBACK_TEXT, MAX_STEPS, Agent, strip_thinking
from app.game import GameState
from app.guardrails import wants_to_move
from app.memory import Memory
from tests.test_retriever import QueryEmbedder


class MemoryStore:
    def __init__(self):
        self.state, self.events = GameState(), []

    def load(self, game_id):
        return self.state

    def save(self, game_id, state):
        self.state = state

    def add_event(self, game_id, player, master):
        self.events.append((len(self.events) + 1, player, master))
        return len(self.events)

    def recent_events(self, game_id, limit):
        return self.events[-limit:]


class FakeRetriever:
    def search(self, query, k=3):
        return []

    def secret_texts(self):
        return []

    def revealed_secret(self):
        return ["Правда о кузнеце"]

    def at_location(self, location):
        return []


class Message(NS):
    def model_dump(self, **_):
        return {"role": "assistant", "content": self.content}


class LoopingClient:
    """Модель, которая бесконечно вызывает инструмент."""
    def __init__(self):
        self.calls = 0
        self.chat = NS(completions=self)

    def create(self, **kwargs):
        self.calls += 1
        call = NS(id="1", function=NS(name="move", arguments='{"location": "forge"}'))
        tool_calls = None if kwargs.get("tool_choice") == "none" else [call]
        return NS(choices=[NS(message=Message(content="Готово", tool_calls=tool_calls))])


def make_agent(client, store):
    memory = Memory(store, QdrantClient(":memory:"), QueryEmbedder(), 2)
    return Agent(client, "m", FakeRetriever(), store, memory, "t")


def test_step_limit_state_and_memory():
    client, store = LoopingClient(), MemoryStore()
    assert make_agent(client, store).reply("иду") == "Готово"
    assert client.calls == MAX_STEPS + 1
    assert store.state.location == "forge"
    assert len(store.events) == 1


def test_model_is_not_called_after_death():
    store = MemoryStore()
    store.state.hp = 0
    assert make_agent(None, store).reply("иду") == DEATH_TEXT


def test_recall_skips_recent_events():
    agent = make_agent(None, MemoryStore())
    for i in range(6):
        agent.memory.add("t", f"ход {i}", "ответ", [])
    found = agent.memory.recall("t", "ход", k=10)
    assert sorted(found) == ["Игрок: ход 0", "Игрок: ход 1"]


def test_strip_thinking():
    assert strip_thinking("<think>\nхм\n</think>\n\nПривет") == "Привет"


class OneCall(LoopingClient):
    def __init__(self, name, arguments):
        super().__init__()
        self.name, self.arguments = name, arguments

    def create(self, **kwargs):
        self.calls += 1
        call = NS(id="1", function=NS(name=self.name, arguments=self.arguments))
        tool_calls = [call] if self.calls == 1 else None
        return NS(choices=[NS(message=Message(content="Ответ модели", tool_calls=tool_calls))])


def test_refusal_is_answered_by_code():
    client = OneCall("attack", '{"enemy": "goblin", "weapon": "кинжал"}')
    assert make_agent(client, MemoryStore()).reply("бью гоблина") == "Здесь нет такого противника."
    assert client.calls == 1


def test_no_move_without_request():
    store = MemoryStore()
    client = OneCall("move", '{"location": "forge"}')
    make_agent(client, store).reply("Как мне заработать денег?")
    assert store.state.location == "village" and client.calls == 2


@pytest.mark.parametrize("text,expected", [
    ("Иду в таверну", True), ("Пытаюсь убежать к кузнецу", True), ("Возвращаюсь в деревню", True),
    ("Как мне заработать денег?", False), ("Что видел племянник?", False)])
def test_move_intent(text, expected):
    assert wants_to_move(text) is expected


@pytest.mark.parametrize("approved,gold", [(True, 5), (False, 10)])
def test_purchase_waits_for_human(approved, gold):
    store = MemoryStore()
    store.state.location = "forge"
    agent = make_agent(OneCall("buy", '{"item": "кинжал"}'), store)
    assert agent.reply("покупаю кинжал") == "Купить кинжал за 5 золотых?"
    assert store.state.gold == 10 and store.events == []  # до ответа ничего не изменилось
    answer = agent.confirm(approved)
    assert store.state.gold == gold and agent.question is None and len(store.events) == 1
    assert answer == ("Ответ модели" if approved else "Покупка отменена.")


def test_impossible_purchase_is_not_asked():
    store = MemoryStore()
    store.state.location = "forge"
    agent = make_agent(OneCall("buy", '{"item": "меч"}'), store)
    assert "Не хватает золота" in agent.reply("покупаю меч") and agent.question is None


class Liar(LoopingClient):
    """Модель, которая объявляет о покупке, не вызывая инструмент."""
    def create(self, **kwargs):
        return NS(choices=[NS(message=Message(content="Щит куплен и добавлен в инвентарь.", tool_calls=None))])


def test_fake_purchase_is_not_shown():
    store = MemoryStore()
    assert make_agent(Liar(), store).reply("покупаю щит") == FALLBACK_TEXT
    assert store.state.gold == 10
