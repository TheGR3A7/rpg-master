"""Память партии: Postgres хранит журнал, Qdrant ищет по нему по смыслу."""
from qdrant_client import QdrantClient, models

EVENTS = "events"
HISTORY_TURNS = 4


class Memory:
    def __init__(self, store, client: QdrantClient, embedder, dense_size: int):
        self.store, self.client, self.embedder = store, client, embedder
        if not client.collection_exists(EVENTS):
            client.create_collection(
                EVENTS,
                vectors_config={"dense": models.VectorParams(size=dense_size, distance=models.Distance.COSINE)},
                sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)},
            )

    def add(self, game_id: str, player: str, master: str, actions: list[str]) -> None:
        event_id = self.store.add_event(game_id, player, master)
        # В долгую память не кладём ответ мастера: выдумки не должны стать "фактами"
        text = "\n".join([f"Игрок: {player}", *actions])
        self.client.upsert(EVENTS, points=[models.PointStruct(
            id=event_id, vector=self.embedder.embed_documents([text])[0],
            payload={"game_id": game_id, "text": text})])

    def history(self, game_id: str) -> list[dict]:
        messages = []
        for _, player, master in self.store.recent_events(game_id, HISTORY_TURNS):
            messages += [{"role": "user", "content": player}, {"role": "assistant", "content": master}]
        return messages

    def recall(self, game_id: str, query: str, k: int = 3) -> list[str]:
        recent = [row[0] for row in self.store.recent_events(game_id, HISTORY_TURNS)]
        flt = models.Filter(
            must=[models.FieldCondition(key="game_id", match=models.MatchValue(value=game_id))],
            must_not=[models.HasIdCondition(has_id=recent)] if recent else None)  # свежее уже в истории
        vectors = self.embedder.embed_query(query)
        points = self.client.query_points(
            EVENTS,
            prefetch=[models.Prefetch(query=vectors[n], using=n, filter=flt, limit=10) for n in ("dense", "bm25")],
            query=models.FusionQuery(fusion=models.Fusion.RRF), limit=k).points
        return [p.payload["text"] for p in points]

    def reset(self, game_id: str) -> None:
        match = models.FieldCondition(key="game_id", match=models.MatchValue(value=game_id))
        self.client.delete(EVENTS, points_selector=models.Filter(must=[match]))
