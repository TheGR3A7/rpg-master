"""HTTP API и веб-чат: uvicorn app.api:app"""
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from langfuse import get_client, propagate_attributes
from openai import APIError
from pydantic import BaseModel, Field

PAGE = Path(__file__).parent / "static" / "index.html"
GAME_ID = r"^[A-Za-z0-9_-]{1,40}$"


class Game(BaseModel):
    game_id: str = Field("default", pattern=GAME_ID)


class Turn(Game):
    text: str = Field(min_length=1, max_length=2000)


class Confirm(Game):
    approved: bool


class Feedback(BaseModel):
    trace_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    value: int = Field(ge=0, le=1)


def create_app(factory=None) -> FastAPI:
    lock = threading.Lock()  # одна модель: ходы выполняются по очереди
    resources = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if factory:
            resources["make"] = factory
        else:
            from app.bootstrap import agent_factory
            resources["make"] = agent_factory()
        yield
        get_client().flush()

    app = FastAPI(title="RPG Master", lifespan=lifespan)

    def view(agent, answer: str | None = None) -> dict:
        return {"answer": answer, "question": agent.question, "trace_id": agent.trace_id,
                "usage": agent.usage if answer else None,
                "state": agent.store.load(agent.game_id).as_dict()}

    def play(agent, action) -> dict:
        try:
            with propagate_attributes(session_id=f"web-{agent.game_id}"):
                return view(agent, action())
        except APIError as e:
            raise HTTPException(503, "Модель недоступна, проверьте LM Studio") from e

    @app.get("/")
    def index():
        return FileResponse(PAGE)

    @app.get("/api/state/{game_id}")
    def state(game_id: str):
        game = Game(game_id=game_id) if game_id.replace("-", "").replace("_", "").isalnum() else Game()
        with lock:
            agent = resources["make"](game.game_id)
            return view(agent) | {"history": agent.memory.history(game.game_id)}

    @app.post("/api/turn")
    def turn(body: Turn):
        with lock:
            agent = resources["make"](body.game_id)
            if agent.question:
                raise HTTPException(409, "Сначала ответьте «да» или «нет»")
            return play(agent, lambda: agent.reply(body.text))

    @app.post("/api/confirm")
    def confirm(body: Confirm):
        with lock:  # под замком, чтобы двойной клик не купил дважды
            agent = resources["make"](body.game_id)
            if not agent.question:
                raise HTTPException(409, "Подтверждать нечего")
            return play(agent, lambda: agent.confirm(body.approved))

    @app.post("/api/new")
    def new(body: Game):
        with lock:
            agent = resources["make"](body.game_id)
            agent.reset()
            return view(agent)

    @app.post("/api/feedback")
    def feedback(body: Feedback):
        # score_id один на трейс: повторный клик меняет оценку, а не добавляет новую
        get_client().create_score(name="user_feedback", value=body.value, trace_id=body.trace_id,
                                  data_type="BOOLEAN", score_id=f"{body.trace_id}-feedback")
        return {"ok": True}

    return app


app = create_app()
