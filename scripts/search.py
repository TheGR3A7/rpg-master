"""Поиск руками: python -m scripts.search "кто чинит мечи" [--mode bm25] [--rerank] [--secret]"""
import argparse

from qdrant_client import QdrantClient

from app.config import settings
from app.embeddings import Embedder
from app.reranker import Reranker
from app.retriever import Retriever

parser = argparse.ArgumentParser()
parser.add_argument("query")
parser.add_argument("--mode", choices=["dense", "bm25", "hybrid"], default="hybrid")
parser.add_argument("--rerank", action="store_true")
parser.add_argument("--secret", action="store_true")
args = parser.parse_args()

retriever = Retriever(QdrantClient(url=settings.qdrant_url), Embedder(), Reranker() if args.rerank else None)
for hit in retriever.search(args.query, mode=args.mode, include_secret=args.secret):
    print(f"{hit['score']:7.3f}  {hit['doc_id']} / {hit['section']}: {hit['text'][:90]}")
