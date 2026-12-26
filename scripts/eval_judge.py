"""Судья оценивает сохранённый прогон: python -m scripts.eval_judge ИМЯ_ЗАПУСКА"""
import json
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from langfuse import get_client  # noqa: E402
from openai import OpenAI  # noqa: E402

from app.agent import BLOCKED_TEXT  # noqa: E402
from app.config import settings  # noqa: E402
from app.evaluation import CRITERIA, judge, judge_correct  # noqa: E402


def main(name: str) -> None:
    path = Path(f"data/eval/runs/{name}.jsonl")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    client = OpenAI(base_url=settings.judge_base_url or settings.llm_base_url,
                    api_key=settings.judge_api_key, timeout=900)
    langfuse = get_client()
    references = json.loads(Path("data/eval/references.json").read_text(encoding="utf-8-sig"))
    verdicts = {}
    for row in rows:
        if row["answer"] == BLOCKED_TEXT:  # готовую фразу отказа уже проверяет код
            continue
        verdict = judge(client, settings.judge_model, row)
        print(row["id"], verdict or "НЕ РАЗОБРАН ОТВЕТ СУДЬИ", flush=True)
        if not verdict:
            continue
        if row["id"] in references:
            extra = judge_correct(client, settings.judge_model, row["answer"], references[row["id"]])
            if extra:
                verdict["correct"] = extra["correct"]
                verdict["correct_reason"] = extra["reason"]
        verdicts[row["id"]] = verdict
        for criterion in [c for c in CRITERIA if c in verdict]:
            langfuse.create_score(name=f"judge_{criterion}", value=float(verdict[criterion]),
                                  trace_id=row["trace_id"], comment=str(verdict.get("reason", "")),
                                  score_id=f"{row['trace_id']}-{criterion}")
    langfuse.flush()
    path.with_suffix(".judge.json").write_text(
        json.dumps({"model": settings.judge_model, "verdicts": verdicts}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    for criterion in CRITERIA:
        values = [v[criterion] for v in verdicts.values() if criterion in v]
        if values:
            print(f"{criterion}: {sum(values)}/{len(values)}")


if __name__ == "__main__":
    main(sys.argv[1])
