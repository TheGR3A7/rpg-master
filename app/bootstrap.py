"""Сборка настоящего агента: общая для консоли и веб-сервера."""
from dotenv import load_dotenv

load_dotenv()  # Langfuse читает ключи из переменных окружения

from langfuse.openai import OpenAI  # noqa: E402
from langgraph.checkpoint.postgres import PostgresSaver  # noqa: E402
from psycopg.rows import dict_row  # noqa: E402
from psycopg_pool import ConnectionPool  # noqa: E402
from qdrant_client import QdrantClient  # noqa: E402

from app.agent import Agent  # noqa: E402
from app.config import settings  # noqa: E402
from app.embeddings import DENSE_SIZE, Embedder  # noqa: E402
from app.llm import get_model  # noqa: E402
from app.memory import Memory  # noqa: E402
from app.reranker import Reranker  # noqa: E402
from app.retriever import Retriever  # noqa: E402
from app.store import PostgresStore  # noqa: E402


def agent_factory(rerank: bool = False):
    """Тяжёлое создаётся один раз, а агент на каждую партию свой."""
    client = OpenAI(base_url=settings.llm_base_url, api_key=settings.llm_api_key, timeout=600)
    model = get_model(client)
    qdrant, embedder = QdrantClient(url=settings.qdrant_url), Embedder()
    retriever = Retriever(qdrant, embedder, Reranker() if rerank else None)
    store = PostgresStore(settings.database_url)
    memory = Memory(store, qdrant, embedder, DENSE_SIZE)
    pool = ConnectionPool(settings.database_url, check=ConnectionPool.check_connection,
                          kwargs={"autocommit": True, "row_factory": dict_row})
    saver = PostgresSaver(pool)
    saver.setup()  # создаёт свои таблицы

    def make(game_id: str) -> Agent:
        agent = Agent(client, model, retriever, store, memory, game_id,
                      guard_llm=settings.guard_llm, checkpointer=saver)
        agent.restore()  # вдруг партия ждёт ответа «да/нет»
        return agent

    return make
