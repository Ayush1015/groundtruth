from fastapi.testclient import TestClient

from groundtruth.service.app import create_app


def test_health(config):
    client = TestClient(create_app(config))
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["chunks"] > 0


def test_search(config):
    client = TestClient(create_app(config))
    body = client.get("/search", params={"q": "HMAC signatures", "k": 2}).json()
    assert body["query"] == "HMAC signatures"
    assert body["hits"]


def test_draft_returns_accepted_and_refused(config):
    client = TestClient(create_app(config))
    body = client.post(
        "/draft",
        json={"jd_text": "- Experience with PostgreSQL\n- Experience with LangGraph", "jd_title": "t"},
    ).json()
    assert "accepted" in body and "refused" in body
    assert body["stats"]["requirements"] == 2
    assert body["trace"]


def test_stats(config):
    client = TestClient(create_app(config))
    assert client.get("/stats").json()["repos"] == ["ledger-service"]
