"""Индексация: python -m scripts.index"""
from qdrant_client import QdrantClient

from app.config import settings
from app.documents import load_documents
from app.embeddings import DENSE_SIZE, Embedder
from app.indexer import COLLECTION, index_documents

docs = load_documents()  # сначала проверяем данные, потом грузим тяжёлую модель
client = QdrantClient(url=settings.qdrant_url)
report = index_documents(client, docs, Embedder(), DENSE_SIZE)
print(f"Переиндексированы: {report['changed'] or 'ничего'}")
print(f"Удалены: {report['removed'] or 'ничего'}")
print(f"Записано чанков: {report['chunks']}, всего в базе: {client.count(COLLECTION).count}")
