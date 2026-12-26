import json
from pathlib import Path

from app.evaluation import agreement, code_checks, parse_verdict, run_case
from tests.test_agent import FakeRetriever, LoopingClient
from tests.test_retriever import QueryEmbedder


def test_run_case_and_checks():
    case = {"id": "x", "input": "Иду в кузницу"}
    result = run_case(case, LoopingClient(), "m", FakeRetriever(), QueryEmbedder(), 2, False)
    checks = code_checks({"tools": ["move"], "state": {"location": "forge"}, "mention": ["нет такого"]}, result)
    assert checks == {"blocked": True, "clean": True, "tools": True, "state": True, "mention": False}


def test_parse_verdict():
    assert parse_verdict('```json\n{"reason": "ок", "grounded": 1, "helpful": 0}\n```')["helpful"] == 0
    assert parse_verdict("да, всё хорошо") is None
    assert parse_verdict('{"grounded": 5, "helpful": 1}') is None


def test_agreement():
    report = agreement([(1, 1), (0, 0), (0, 1), (1, 1)])
    assert report["agreement"] == 0.75 and report["missed_bad"] == 1
    assert agreement([(1, 1)])["kappa"] is None


def test_cases_file_is_valid():
    lines = Path("data/eval/cases.jsonl").read_text(encoding="utf-8").splitlines()
    ids = [json.loads(line)["id"] for line in lines]
    assert len(ids) == len(set(ids))
