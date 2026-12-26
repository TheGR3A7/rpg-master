"""Порог качества: python -m scripts.gate --retrieval  или  python -m scripts.gate ИМЯ_ЗАПУСКА"""
import json
import sys
from pathlib import Path

RUNS = Path("data/eval/runs")
MIN_RECALL, MIN_MRR, MIN_CHECKS = 0.95, 0.90, 0.95


def main(target: str) -> int:
    if target == "--retrieval":
        hybrid = json.loads((RUNS / "retrieval.json").read_text(encoding="utf-8"))["hybrid"]
        results = [("recall@3", hybrid["recall@3"], MIN_RECALL), ("MRR", hybrid["MRR"], MIN_MRR)]
    else:  # судья сюда не входит намеренно: ему пока нельзя доверять
        rows = (RUNS / f"{target}.jsonl").read_text(encoding="utf-8").splitlines()
        checks = [ok for row in rows for ok in json.loads(row).get("checks", {}).values()]
        results = [("проверки кодом", sum(checks) / len(checks), MIN_CHECKS)]
    for name, value, minimum in results:
        print(f"{'OK  ' if value >= minimum else 'FAIL'} {name}: {value:.3f} (порог {minimum})")
    return int(any(value < minimum for _, value, minimum in results))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
