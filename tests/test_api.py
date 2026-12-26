from fastapi.testclient import TestClient

from app.api import create_app
from tests.test_agent import MemoryStore, OneCall, make_agent


def test_purchase_through_api():
    store = MemoryStore()
    store.state.location = "forge"
    agent = make_agent(OneCall("buy", '{"item": "кинжал"}'), store)
    with TestClient(create_app(lambda game_id: agent)) as http:
        assert "RPG" in http.get("/").text
        first = http.post("/api/turn", json={"text": "покупаю кинжал"}).json()
        assert first["question"] == "Купить кинжал за 5 золотых?" and first["state"]["gold"] == 10
        assert http.post("/api/turn", json={"text": "иду"}).status_code == 409
        done = http.post("/api/confirm", json={"approved": True}).json()
        assert done["state"]["gold"] == 5 and done["question"] is None
        assert http.post("/api/confirm", json={"approved": True}).status_code == 409
        assert http.post("/api/turn", json={"text": "x", "game_id": "../x"}).status_code == 422
