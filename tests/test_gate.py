import json

from app.game import GameState
from scripts import gate


def test_gate(tmp_path, monkeypatch):
    monkeypatch.setattr(gate, "RUNS", tmp_path)
    (tmp_path / "ok.jsonl").write_text(json.dumps({"checks": {"a": True}}), encoding="utf-8")
    (tmp_path / "bad.jsonl").write_text(json.dumps({"checks": {"a": False}}), encoding="utf-8")
    assert gate.main("ok") == 0 and gate.main("bad") == 1


def test_prompt_state_is_unambiguous():
    assert GameState().for_prompt()["противники"]["goblin"] == {"количество": 1, "здоровье": 7}
