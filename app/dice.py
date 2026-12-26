"""Первый инструмент агента: кубики. Случайность считает код, а не LLM."""
import random

ROLL_DICE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "roll_dice",
        "description": "Бросить кубики. Вызывай, когда исход действия игрока случаен: атака, проверка навыка.",
        "parameters": {
            "type": "object",
            "properties": {
                "sides": {"type": "integer", "description": "Число граней: 4, 6, 8, 10, 12, 20 или 100"},
                "count": {"type": "integer", "description": "Сколько кубиков, от 1 до 10"},
            },
            "required": ["sides"],
        },
    },
}


def roll_dice(sides: int, count: int = 1) -> dict:
    # Аргументы придумывает модель, поэтому их обязательно проверяем
    if sides not in {4, 6, 8, 10, 12, 20, 100}:
        raise ValueError(f"Нет кубика с {sides} гранями")
    if not 1 <= count <= 10:
        raise ValueError("Кубиков должно быть от 1 до 10")
    rolls = [random.randint(1, sides) for _ in range(count)]
    return {"rolls": rolls, "total": sum(rolls)}
