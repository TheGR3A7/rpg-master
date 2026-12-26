"""Прогон: python -m scripts.eval_run ИМЯ_ЗАПУСКА [ФАЙЛ_СЛУЧАЕВ]"""
import csv
import json
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from langfuse import Evaluation, get_client  # noqa: E402
from langfuse.openai import OpenAI  # noqa: E402
from qdrant_client import QdrantClient  # noqa: E402

from app.config import settings  # noqa: E402
from app.embeddings import DENSE_SIZE, Embedder  # noqa: E402
from app.evaluation import code_checks, run_case  # noqa: E402
from app.llm import get_model  # noqa: E402
from app.retriever import Retriever  # noqa: E402

RUNS = Path("data/eval/runs")


def main(name: str, cases_file: str = "data/eval/cases.jsonl") -> None:
    dataset = f"rpg-master-{Path(cases_file).stem}"
    lines = Path(cases_file).read_text(encoding="utf-8-sig").splitlines()
    cases = {c["id"]: c for c in (json.loads(line) for line in lines if line.strip())}

    langfuse = get_client()
    langfuse.create_dataset(name=dataset)
    for case in cases.values():  # одинаковый id обновляет запись, а не плодит копии
        langfuse.create_dataset_item(dataset_name=dataset, id=case["id"], input=case,
                                     expected_output=case["expect"])

    client = OpenAI(base_url=settings.llm_base_url, api_key=settings.llm_api_key, timeout=600)
    model, embedder = get_model(client), Embedder()
    retriever = Retriever(QdrantClient(url=settings.qdrant_url), embedder)
    rows = {}

    def task(*, item, **_):
        case = item.input
        print(f"  {case['id']}...", flush=True)
        result = run_case(case, client, model, retriever, embedder, DENSE_SIZE, settings.guard_llm)
        rows[case["id"]] = {"id": case["id"], "input": case["input"], **result}
        return result

    def evaluator(*, input, output, expected_output, **_):
        checks = code_checks(expected_output, output)
        rows[input["id"]]["checks"] = checks
        return [Evaluation(name=f"code_{k}", value=float(v)) for k, v in checks.items()]

    items = [i for i in langfuse.get_dataset(dataset).items if i.id in cases]
    report = langfuse.run_experiment(name=name, run_name=name, data=items, task=task,
                                     evaluators=[evaluator], max_concurrency=1,
                                     metadata={"model": model})
    for item_result in report.item_results:
        case_id = item_result.item.id
        rows[case_id].update(trace_id=item_result.trace_id)
    langfuse.flush()

    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / f"{name}.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows.values()), encoding="utf-8")
    references = json.loads(Path("data/eval/references.json").read_text(encoding="utf-8-sig"))
    labels = RUNS / f"{name}.labels.csv"
    if not labels.exists():  # не затирать вашу разметку
        with labels.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f, delimiter=";")
            writer.writerow(["id", "input", "answer", "grounded", "helpful", "correct", "comment", "reference", "facts"])
            for r in rows.values():
                writer.writerow([r["id"], r["input"], r["answer"], "", "", "", "", references.get(r["id"], ""), r["facts"]])

    print(f"\nГотово: {len(rows)} из {len(cases)}")
    for check in sorted({k for r in rows.values() for k in r.get("checks", {})}):
        values = {r["id"]: r["checks"][check] for r in rows.values() if check in r.get("checks", {})}
        failed = [i for i, ok in values.items() if not ok]
        print(f"{check:8} {len(values) - len(failed)}/{len(values)}  {' '.join(failed)}")


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit("Укажите имя запуска: python -m scripts.eval_run baseline")
    main(*sys.argv[1:])
