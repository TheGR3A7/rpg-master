"""Сравнение прогонов в одной таблице: python -m scripts.report baseline run2"""
import json
import sys
from pathlib import Path

from app.config import settings
from app.evaluation import CRITERIA
from app.metrics import percentile

RUNS = Path("data/eval/runs")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def share(values: list) -> str:
    return f"{sum(values) / len(values):.0%} ({len(values)})" if values else "—"


def summarize(name: str) -> dict[str, str]:
    rows = [json.loads(x) for x in (RUNS / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]
    verdicts = read_json(RUNS / f"{name}.judge.json").get("verdicts", {}).values()
    report = {"проверки кодом": share([ok for r in rows for ok in r.get("checks", {}).values()])}
    for c in CRITERIA:
        report[f"судья: {c}"] = share([v[c] for v in verdicts if c in v])
    used = [r["usage"] for r in rows if r.get("usage", {}).get("calls")]  # без ходов, где модель не звали
    seconds = [u["seconds"] for u in used]
    report["время, среднее / p95"] = (
        f"{sum(seconds) / len(seconds):.0f} / {percentile(seconds, 0.95):.0f} с" if seconds else "—")
    for key, title in (("input_tokens", "входные токены"), ("output_tokens", "выходные токены")):
        report[title] = f"{sum(u[key] for u in used) / len(used):.0f}" if used else "—"
    for stage in ("classifier", "rewrite", "retrieve", "master", "retry"):
        times = [u["stages"][stage] for u in used if stage in u.get("stages", {})]
        report[f"этап {stage}, с"] = f"{sum(times) / len(times):.1f}" if times else "—"
    if settings.price_input or settings.price_output:  # если модель станет платной
        cost = [u["input_tokens"] * settings.price_input + u["output_tokens"] * settings.price_output for u in used]
        report["цена 1000 ходов, $"] = f"{sum(cost) / len(cost) / 1000:.2f}" if cost else "—"
    return report


def main(names: list[str]) -> None:
    reports = [summarize(n) for n in names]
    print(f"{'метрика':24}" + "".join(f"{n:>18}" for n in names))
    for metric in reports[0]:
        print(f"{metric:24}" + "".join(f"{r[metric]:>18}" for r in reports))
    for variant, values in read_json(RUNS / "retrieval.json").items():
        print(f"поиск {variant:16} " + "  ".join(f"{m}={v:.3f}" for m, v in values.items()))


if __name__ == "__main__":
    if not sys.argv[1:]:
        sys.exit("Укажите запуски: python -m scripts.report baseline run2")
    main(sys.argv[1:])
