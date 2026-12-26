"""Метрики поиска (на уровне документов) и расходов."""
import math


def recall(found: list[str], relevant: list[str]) -> float:
    return len(set(found) & set(relevant)) / len(set(relevant))


def reciprocal_rank(found: list[str], relevant: list[str]) -> float:
    return next((1 / place for place, doc_id in enumerate(found, 1) if doc_id in relevant), 0.0)


def precision(found: list[str], relevant: list[str]) -> float:
    """Доля нужных среди найденных документов."""
    return len(set(found) & set(relevant)) / len(set(found)) if found else 0.0


def percentile(values: list[float], share: float) -> float:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(share * len(ordered)) - 1)]


def usage_line(usage: dict) -> str:
    return (f"{usage['seconds']:.0f} с · вход {usage['input_tokens']} · выход {usage['output_tokens']}"
            f" · вызовов {usage['calls']}")
