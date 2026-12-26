"""Structured Output: сервер заставляет модель отвечать строго по JSON-схеме."""
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError


class Cheating(BaseModel):
    model_config = ConfigDict(extra="forbid")
    cheating: bool


class Verdict(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reason: str  # сначала объяснение, потом оценки: модель пишет поля по порядку
    grounded: Literal[0, 1]
    helpful: Literal[0, 1]


class Correctness(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reason: str
    correct: Literal[0, 1]


def response_format(model: type[BaseModel]) -> dict:
    return {"type": "json_schema", "json_schema": {
        "name": model.__name__, "strict": True, "schema": model.model_json_schema()}}


def parse(model: type[BaseModel], text: str | None):
    """Даже со схемой ответ проверяем: сервер может её не поддержать или обрезать."""
    match = re.search(r"\{.*\}", re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL), re.DOTALL)
    if not match:
        return None
    try:
        return model.model_validate_json(match.group())
    except ValidationError:
        return None
