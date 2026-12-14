from fastapi.testclient import TestClient

from app.api import create_app
from app.config import Settings
from app.llm.providers import FakeProvider

client = TestClient(create_app(Settings(), FakeProvider()))


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_recommendations_endpoint():
    body = client.get("/users/u001/recommendations", params={"k": 5}).json()
    assert len(body["items"]) == 5
    assert {"retrieval", "filtering", "ranking", "reranking"} == set(body["timings_ms"])


def test_chat_endpoint_and_metrics():
    resp = client.post("/chat", json={"user_id": "u001", "message": "algo para a cozinha até R$ 500"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["items"] and all(i["price"] <= 500 for i in body["items"])
    metrics = client.get("/metrics").json()
    assert metrics["counters"]["chat_requests"] >= 1
    assert "p95" in metrics["latency_ms"]["chat_total"]


def test_chat_validates_input():
    assert client.post("/chat", json={"user_id": "u001", "message": ""}).status_code == 422
    assert client.post("/chat", json={"user_id": "u001", "message": "   "}).status_code == 422
