from app.metrics import percentile, precision, usage_line
from tests.test_agent import LoopingClient, MemoryStore, make_agent


def test_precision_and_percentile():
    assert precision(["a", "a", "b"], ["a"]) == 0.5
    assert precision([], ["a"]) == 0
    assert percentile([1, 2, 3, 4], 0.5) == 2 and percentile([5], 0.95) == 5


def test_usage_is_summed_and_reset_each_turn():
    client = LoopingClient()
    agent = make_agent(client, MemoryStore())
    agent.reply("иду")
    assert agent.usage["calls"] == client.calls and agent.usage["seconds"] > 0
    assert "вызовов" in usage_line(agent.usage)
