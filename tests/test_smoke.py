import numpy as np
from fastapi.testclient import TestClient

from labor_rag import api
from labor_rag.answer import Answer
from labor_rag.api import app
from labor_rag.chunking import fixed_size


def test_health_ok_without_a_database(monkeypatch):
    monkeypatch.setattr(api, "_state", {})
    monkeypatch.setattr("labor_rag.embeddings.get", lambda name: object())
    monkeypatch.setattr(api.db, "connect", lambda **kw: 1 / 0)  # must not be needed
    r = TestClient(app).get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_fixed_size_covers_korean_text():
    text = "근로기준법 제60조 연차 유급휴가. " * 40
    chunks = fixed_size(text, size=100, overlap=10)
    assert chunks[0] == text[:100]
    assert all(len(c) <= 100 for c in chunks)


def test_engine_failure_is_reported_without_secrets(monkeypatch):
    def boom():
        raise RuntimeError("cannot reach postgresql://postgres.x:secretpw@host:5432/postgres")

    monkeypatch.setattr(api.db, "connect", boom)
    monkeypatch.setattr(api, "SEARCH_BACKEND", "supabase")
    monkeypatch.setattr(api, "_state", {})
    monkeypatch.setattr("labor_rag.embeddings.get", lambda name: object())
    client = TestClient(app)
    r = client.post("/ask", json={"question": "연차는 며칠인가요?"})
    assert r.status_code == 503
    assert "secretpw" not in r.text and "RuntimeError" in r.text
    r = client.get("/health")
    assert r.status_code == 503 and r.json()["status"] == "error"
    assert "secretpw" not in r.text


class FakeEmbedder:
    def embed(self, texts, *, is_query=False):
        return np.eye(1, 1024, dtype=np.float32)


def test_ask_answers_when_the_log_database_is_down(monkeypatch):
    calls = []

    def down(**kw):
        calls.append(kw)
        raise RuntimeError("tenant not found")

    monkeypatch.setenv("DATABASE_URL", "postgresql://gone")
    monkeypatch.setattr(api.db, "connect", down)
    monkeypatch.setattr(api, "_state", {})
    monkeypatch.setattr("labor_rag.embeddings.get", lambda name: FakeEmbedder())
    monkeypatch.setattr(
        "labor_rag.answer.answer_gemini",
        lambda q, hits, budget_s: Answer("15일 [1]", [], False, "stop", 1, 1, 0.1, model="fake"),
    )
    client = TestClient(app)
    for _ in range(2):
        r = client.post("/ask", json={"question": "연차는 며칠인가요?"})
        assert r.status_code == 200
        assert r.json()["query_id"] is None and len(r.json()["sources"]) == 5
    assert len(calls) == 1  # the second question does not wait for the dead database again


def test_only_the_github_pages_site_may_call_from_a_browser():
    def allowed(origin):
        r = TestClient(app).options(
            "/ask", headers={"Origin": origin, "Access-Control-Request-Method": "POST"}
        )
        return r.headers.get("access-control-allow-origin")

    assert allowed("https://shubham000000.github.io") == "https://shubham000000.github.io"
    assert allowed("https://example.com") is None
