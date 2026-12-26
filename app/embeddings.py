"""Две модели: dense ищет по смыслу, BM25 по словам."""
from functools import lru_cache
from pathlib import Path

from fastembed import SparseTextEmbedding, TextEmbedding
from qdrant_client import models

DENSE_MODEL = "intfloat/multilingual-e5-large"
SPARSE_MODEL = "Qdrant/bm25"
DENSE_SIZE = 1024
CACHE_DIR = str(Path.home() / ".cache" / "fastembed")  # вне проекта и вне OneDrive


class Embedder:
    name = f"{DENSE_MODEL}+{SPARSE_MODEL}-ru"

    def __init__(self):
        self.dense = TextEmbedding(DENSE_MODEL, cache_dir=CACHE_DIR)
        self.sparse = SparseTextEmbedding(SPARSE_MODEL, cache_dir=CACHE_DIR, language="russian")
        # Один и тот же запрос всегда даёт один вектор, поэтому его можно не считать повторно
        self.embed_query = lru_cache(maxsize=512)(self.embed_query)

    def embed_documents(self, texts: list[str]) -> list[dict]:
        # e5 обучена на префиксах: "passage: " для документов, "query: " для запросов
        dense = self.dense.embed([f"passage: {t}" for t in texts])
        sparse = self.sparse.passage_embed(texts)
        return [
            {"dense": d.tolist(), "bm25": models.SparseVector(indices=s.indices.tolist(), values=s.values.tolist())}
            for d, s in zip(dense, sparse)
        ]

    def embed_query(self, text: str) -> dict:
        dense = next(iter(self.dense.embed([f"query: {text}"])))
        sparse = next(iter(self.sparse.query_embed(text)))
        return {
            "dense": dense.tolist(),
            "bm25": models.SparseVector(indices=sparse.indices.tolist(), values=sparse.values.tolist()),
        }
