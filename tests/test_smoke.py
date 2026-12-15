from fastapi.testclient import TestClient

from labor_rag.api import app
from labor_rag.chunking import fixed_size


def test_health():
    assert TestClient(app).get("/health").json()["status"] == "ok"


def test_fixed_size_covers_korean_text():
    text = "근로기준법 제60조 연차 유급휴가. " * 40
    chunks = fixed_size(text, size=100, overlap=10)
    assert chunks[0] == text[:100]
    assert all(len(c) <= 100 for c in chunks)


def test_engine_failure_is_reported_without_secrets(monkeypatch):
    from labor_rag import api

    def boom():
        raise RuntimeError("cannot reach postgresql://postgres.x:secretpw@host:5432/postgres")

    monkeypatch.setattr(api.db, "connect", boom)
    monkeypatch.setattr(api, "_state", {})
    monkeypatch.setattr("labor_rag.embeddings.get", lambda name: object())
    client = TestClient(app)
    r = client.post("/ask", json={"question": "연차는 며칠인가요?"})
    assert r.status_code == 503
    assert "secretpw" not in r.text and "RuntimeError" in r.text
    h = client.get("/health").json()
    assert h["engine"] == "error" and "secretpw" not in h["error"]
