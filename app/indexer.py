"""Инкрементальная индексация: пересчитываем только то, что изменилось."""
from qdrant_client import QdrantClient, models

from app.chunking import document_hash, split_document
from app.documents import Document

COLLECTION = "lore"


def ensure_collection(client: QdrantClient, dense_size: int) -> None:
    if client.collection_exists(COLLECTION):
        return
    client.create_collection(
        COLLECTION,
        vectors_config={"dense": models.VectorParams(size=dense_size, distance=models.Distance.COSINE)},
        # IDF: редкие слова (имена) весят больше частых
        sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)},
    )
    # Индексы по полям, по которым будем фильтровать
    for field, schema in [("doc_id", "keyword"), ("type", "keyword"), ("location", "keyword"), ("secret", "bool")]:
        client.create_payload_index(COLLECTION, field, field_schema=schema)


def indexed_hashes(client: QdrantClient) -> dict[str, str]:
    hashes, offset = {}, None
    while True:
        points, offset = client.scroll(COLLECTION, limit=100, offset=offset, with_payload=["doc_id", "hash"])
        hashes.update({p.payload["doc_id"]: p.payload["hash"] for p in points})
        if offset is None:
            return hashes


def index_documents(client: QdrantClient, docs: list[Document], embedder, dense_size: int) -> dict:
    ensure_collection(client, dense_size)
    old = indexed_hashes(client)
    new = {d.id: document_hash(d, embedder.name) for d in docs}

    changed = [d for d in docs if old.get(d.id) != new[d.id]]
    removed = [doc_id for doc_id in old if doc_id not in new]

    chunks = [c for d in changed for c in split_document(d)]
    # Сначала считаем векторы: если тут ошибка, старый индекс останется целым
    vectors = embedder.embed_documents([c["embed_text"] for c in chunks]) if chunks else []

    stale = removed + [d.id for d in changed if d.id in old]
    if stale:
        match = models.FieldCondition(key="doc_id", match=models.MatchAny(any=stale))
        client.delete(COLLECTION, points_selector=models.Filter(must=[match]))
    if chunks:
        client.upsert(COLLECTION, points=[
            models.PointStruct(id=c["id"], vector=v, payload={**c["payload"], "hash": new[c["payload"]["doc_id"]]})
            for c, v in zip(chunks, vectors)
        ])
    return {"changed": [d.id for d in changed], "removed": removed, "chunks": len(chunks)}
