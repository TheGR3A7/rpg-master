"""Сравнение вариантов поиска: python -m scripts.eval_retrieval"""
import json
import sys
from pathlib import Path

from qdrant_client import QdrantClient

from app.config import settings
from app.embeddings import Embedder
from app.metrics import precision, recall, reciprocal_rank
from app.reranker import Reranker
from app.retriever import Retriever

lines = Path("data/eval/retrieval.jsonl").read_text(encoding="utf-8").splitlines()
cases = [json.loads(line) for line in lines if line.strip()]
client, embedder = QdrantClient(url=settings.qdrant_url), Embedder()
variants = {
    "dense": (Retriever(client, embedder), "dense"),
    "bm25": (Retriever(client, embedder), "bm25"),
    "hybrid": (Retriever(client, embedder), "hybrid"),
}
if "--no-rerank" not in sys.argv:  # в CI не качаем вторую тяжёлую модель
    variants["hybrid+rerank"] = (Retriever(client, embedder, Reranker()), "hybrid")
summary = {}
for name, (retriever, mode) in variants.items():
    recalls, precisions, ranks, misses = [], [], [], []
    for case in cases:
        found = [h["doc_id"] for h in retriever.search(case["query"], k=3, mode=mode)]
        recalls.append(recall(found, case["relevant"]))
        precisions.append(precision(found, case["relevant"]))
        ranks.append(reciprocal_rank(found, case["relevant"]))
        if recalls[-1] < 1:
            misses.append(f"    {case['query']} -> {found}")
    values = {"recall@3": recalls, "precision@3": precisions, "MRR": ranks}
    summary[name] = {metric: sum(v) / len(cases) for metric, v in values.items()}
    print(f"{name:14} " + "  ".join(f"{m}={v:.3f}" for m, v in summary[name].items()))
    print("\n".join(misses))

Path("data/eval/runs").mkdir(parents=True, exist_ok=True)
Path("data/eval/runs/retrieval.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
