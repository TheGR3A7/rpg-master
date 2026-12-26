from qdrant_client import QdrantClient, models

from app.documents import load_documents
from app.indexer import COLLECTION, index_documents


class FakeEmbedder:
    """Подмена тяжёлых моделей, чтобы тест работал за секунды."""
    name = "fake"

    def embed_documents(self, texts):
        return [{"dense": [1.0, 0.0], "bm25": models.SparseVector(indices=[1], values=[1.0])} for _ in texts]


def test_only_changes_are_reindexed():
    client, docs = QdrantClient(":memory:"), load_documents()
    first = index_documents(client, docs, FakeEmbedder(), 2)
    assert len(first["changed"]) == len(docs)
    assert index_documents(client, docs, FakeEmbedder(), 2)["chunks"] == 0

    edited = docs[0].model_copy(update={"text": "## Новое\nОдин раздел."})
    report = index_documents(client, [edited, *docs[2:]], FakeEmbedder(), 2)
    assert report["changed"] == [edited.id]
    assert report["removed"] == [docs[1].id]
    points, _ = client.scroll(COLLECTION, limit=100)
    assert [p.payload["section"] for p in points if p.payload["doc_id"] == edited.id] == ["Новое"]
