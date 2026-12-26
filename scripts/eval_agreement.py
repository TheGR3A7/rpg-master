"""Сверка судьи с вашей разметкой: python -m scripts.eval_agreement ИМЯ [ИМЯ ...]"""
import csv
import json
import sys
from pathlib import Path

from app.evaluation import CRITERIA, agreement


def read_labels(path: Path) -> list[dict]:
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:  # Excel мог пересохранить файл в кодировке Windows
        text = path.read_text(encoding="cp1251")
    return list(csv.DictReader(text.splitlines(keepends=True), delimiter=";"))


def main(names: list[str]) -> None:
    pairs = {c: [] for c in CRITERIA}
    for name in names:
        base = Path("data/eval/runs")
        verdicts = json.loads((base / f"{name}.judge.json").read_text(encoding="utf-8"))["verdicts"]
        for row in read_labels(base / f"{name}.labels.csv"):
            for c in CRITERIA:
                human = (row.get(c) or "").strip()
                if human in ("0", "1") and c in verdicts.get(row["id"], {}):
                    judged = verdicts[row["id"]][c]
                    pairs[c].append((int(human), judged))
                    if int(human) != judged:
                        print(f"{c}: {name}/{row['id']} вы={human} судья={judged}: "
                              f"{verdicts[row['id']].get('correct_reason' if c == 'correct' else 'reason', '')}")
    for c in CRITERIA:
        if not pairs[c]:
            print(f"{c}: нет разметки")
            continue
        r = agreement(pairs[c])
        kappa = "не определена" if r["kappa"] is None else f"{r['kappa']:.2f}"
        print(f"{c}: n={r['n']} совпадений={r['agreement']:.0%} kappa={kappa} "
              f"пропустил плохих={r['missed_bad']} зря забраковал={r['false_alarm']}")


if __name__ == "__main__":
    main(sys.argv[1:])
