from qdrant_client import QdrantClient

from app.documents import load_documents
from app.indexer import index_documents
from app.metrics import recall, reciprocal_rank
from app.retriever import Retriever
from tests.test_indexer import FakeEmbedder


class QueryEmbedder(FakeEmbedder):
    def embed_query(self, text):
        return self.embed_documents([text])[0]


def test_secrets_are_hidden_by_default():
    client, embedder = QdrantClient(":memory:"), QueryEmbedder()
    index_documents(client, load_documents(), embedder, 2)
    retriever = Retriever(client, embedder)
    for mode in ("dense", "bm25", "hybrid"):
        assert not any(h["secret"] for h in retriever.search("тайна", k=100, mode=mode))
    assert any(h["secret"] for h in retriever.search("тайна", k=100, include_secret=True))


def test_metrics():
    assert recall(["a", "b"], ["b", "c"]) == 0.5
    assert reciprocal_rank(["a", "b"], ["b"]) == 0.5
    assert reciprocal_rank(["a"], ["b"]) == 0
