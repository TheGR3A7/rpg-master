"""Загрузка лора и правил с проверкой метаданных."""
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


class Document(BaseModel):
    model_config = ConfigDict(extra="forbid")  # опечатка в имени поля вызовет ошибку

    id: str
    type: Literal["location", "character", "item", "history", "rule"]
    title: str
    secret: bool
    location: str | None = None
    related: list[str] = []
    text: str


def parse_document(path: Path) -> Document:
    # utf-8-sig убирает BOM, который иногда добавляют редакторы Windows
    raw = path.read_text(encoding="utf-8-sig")
    parts = raw.split("---", 2)
    if len(parts) != 3 or parts[0].strip():
        raise ValueError(f"{path.name}: нет блока метаданных между ---")
    return Document(**yaml.safe_load(parts[1]), text=parts[2].strip())


def load_documents(data_dir: Path = DATA_DIR) -> list[Document]:
    docs = [parse_document(p) for p in sorted(data_dir.rglob("*.md"))]
    if not docs:
        raise ValueError(f"В {data_dir} нет документов")
    ids = [d.id for d in docs]
    if len(ids) != len(set(ids)):
        raise ValueError("Есть документы с одинаковым id")
    for doc in docs:
        links = doc.related + ([doc.location] if doc.location else [])
        unknown = set(links) - set(ids)
        if unknown:
            raise ValueError(f"{doc.id}: ссылки на несуществующие документы {unknown}")
    return docs
