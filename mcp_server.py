"""MCP-сервер: даёт другим приложениям (LM Studio, IDE) читать мир и партию."""
from functools import lru_cache

from mcp.server import MCPServer
from qdrant_client import QdrantClient

from app.config import settings
from app.embeddings import Embedder
from app.retriever import Retriever
from app.store import PostgresStore

mcp = MCPServer("rpg-master")


@lru_cache
def retriever() -> Retriever:  # модель грузится при первом поиске, а не при старте
    return Retriever(QdrantClient(url=settings.qdrant_url), Embedder())


@mcp.tool()
def search_lore(query: str) -> list[dict]:
    """Найти сведения о мире RPG: места, персонажи, предметы, правила. Секреты не выдаются."""
    return [{k: hit[k] for k in ("title", "section", "text")} for hit in retriever().search(query, k=3)]


@mcp.tool()
def get_state(game_id: str = "default") -> dict:
    """Посмотреть состояние партии: место, здоровье, золото, инвентарь. Только чтение."""
    return PostgresStore(settings.database_url).load(game_id).as_dict()


if __name__ == "__main__":
    mcp.run()  # транспорт stdio: print() здесь нельзя, stdout занят протоколом
