"""Режем документ на чанки по заголовкам ##."""
import hashlib
import re
import uuid

from app.documents import Document


def document_hash(doc: Document, models: str) -> str:
    # Меняется при изменении текста, метаданных или моделей эмбеддингов
    return hashlib.sha256((doc.model_dump_json() + models).encode()).hexdigest()


def split_document(doc: Document) -> list[dict]:
    chunks = []
    for block in re.split(r"(?m)^## ", doc.text):
        if not block.strip():
            continue
        section, _, body = block.partition("\n")
        number = len(chunks)
        chunks.append({
            # Один и тот же чанк всегда получает один и тот же id
            "id": str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc.id}#{number}")),
            "payload": {
                **doc.model_dump(exclude={"id", "text"}),
                "doc_id": doc.id,
                "section": section.strip(),
                "text": body.strip(),
            },
            # Заголовки добавляем в эмбеддинг: без них чанк теряет, о ком он
            "embed_text": f"{doc.title}. {section.strip()}\n{body.strip()}",
        })
    return chunks
