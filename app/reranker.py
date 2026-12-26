"""Cross-encoder читает вопрос и чанк вместе: точнее векторов, но медленнее."""
from fastembed.rerank.cross_encoder import TextCrossEncoder

from app.embeddings import CACHE_DIR

# Лицензия CC BY-NC: для учёбы можно, в коммерческом проекте нужна другая модель
RERANK_MODEL = "jinaai/jina-reranker-v2-base-multilingual"


class Reranker:
    def __init__(self):
        self.model = TextCrossEncoder(RERANK_MODEL, cache_dir=CACHE_DIR)

    def scores(self, query: str, texts: list[str]) -> list[float]:
        return list(self.model.rerank(query, texts))
