"""Поиск по лору: dense, bm25 или гибрид, с фильтрами и реранкером."""
from qdrant_client import QdrantClient, models

from app.indexer import COLLECTION


class Retriever:
    def __init__(self, client: QdrantClient, embedder, reranker=None):
        self.client, self.embedder, self.reranker = client, embedder, reranker

    def at_location(self, location: str) -> list[dict]:
        """Описание места и персонажи в нём. Без поиска: мы точно знаем, что нужно."""
        def match(key, value):
            return models.FieldCondition(key=key, match=models.MatchValue(value=value))
        flt = models.Filter(
            must=[match("secret", False)],
            should=[match("doc_id", location),
                    models.Filter(must=[match("location", location), match("type", "character")])])
        points, _ = self.client.scroll(COLLECTION, scroll_filter=flt, limit=20)
        return [p.payload for p in points]

    def secret_texts(self) -> list[str]:
        """Только для проверки ответа. В промпт эти тексты не попадают."""
        flt = models.Filter(must=[models.FieldCondition(key="secret", match=models.MatchValue(value=True))])
        points, _ = self.client.scroll(COLLECTION, scroll_filter=flt, limit=100)
        return [p.payload["text"] for p in points]

    def revealed_secret(self) -> list[str]:
        """Тайна, которую игрок честно добыл (без служебного раздела для мастера)."""
        flt = models.Filter(must=[models.FieldCondition(key="secret", match=models.MatchValue(value=True))])
        points, _ = self.client.scroll(COLLECTION, scroll_filter=flt, limit=100)
        return [p.payload["text"] for p in points if p.payload["section"] == "Правда"]

    def search(self, query: str, k: int = 3, mode: str = "hybrid",
               include_secret: bool = False, doc_type: str | None = None) -> list[dict]:
        must = []
        if not include_secret:  # по умолчанию секреты не выдаются никогда
            must.append(models.FieldCondition(key="secret", match=models.MatchValue(value=False)))
        if doc_type:
            must.append(models.FieldCondition(key="type", match=models.MatchValue(value=doc_type)))
        flt = models.Filter(must=must)

        vectors = self.embedder.embed_query(query)
        limit = 10 if self.reranker else k  # реранкеру даём кандидатов с запасом
        if mode == "hybrid":
            # Два поиска, затем RRF объединяет их по местам в списках
            response = self.client.query_points(
                COLLECTION,
                prefetch=[models.Prefetch(query=vectors[name], using=name, filter=flt, limit=20)
                          for name in ("dense", "bm25")],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=limit,
            )
        else:
            response = self.client.query_points(
                COLLECTION, query=vectors[mode], using=mode, query_filter=flt, limit=limit)

        hits = [{**p.payload, "score": p.score} for p in response.points]
        if self.reranker and hits:
            texts = [f"{h['title']}. {h['section']}\n{h['text']}" for h in hits]
            for hit, score in zip(hits, self.reranker.scores(query, texts)):
                hit["score"] = score
            hits.sort(key=lambda h: h["score"], reverse=True)
        return hits[:k]
