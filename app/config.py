"""Все настройки проекта в одном месте."""
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # Значения берутся из переменных окружения, затем из .env, затем по умолчанию
    model_config = SettingsConfigDict(env_file=Path(__file__).resolve().parent.parent / ".env", env_file_encoding="utf-8", extra="ignore")

    llm_base_url: str = "http://localhost:1234/v1"
    llm_api_key: str = "lm-studio"
    llm_model: str = ""
    qdrant_url: str = "http://localhost:6333"
    guard_llm: bool = True  # второй слой проверки ввода: +1 вызов модели на ход
    judge_model: str = "google/gemma-4-12b"
    judge_base_url: str = ""  # пусто = тот же сервер, что и у игры
    judge_api_key: str = "lm-studio"
    price_input: float = 0  # $ за миллион токенов, для оценки стоимости
    price_output: float = 0
    database_url: str = "postgresql://rpg:rpg@localhost:15432/rpg"


settings = Settings()
