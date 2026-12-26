"""Клиент LLM. LM Studio говорит на том же протоколе, что и OpenAI API."""
from openai import OpenAI

from app.config import settings


def get_client() -> OpenAI:
    return OpenAI(base_url=settings.llm_base_url, api_key=settings.llm_api_key, timeout=180)


def get_model(client: OpenAI) -> str:
    if settings.llm_model:
        return settings.llm_model
    for model in client.models.list():
        if "embed" not in model.id.lower():  # модели эмбеддингов не умеют в чат
            return model.id
    raise RuntimeError("В LM Studio нет чат-модели. Загрузите Qwen.")
