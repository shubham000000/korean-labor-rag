from fastapi.testclient import TestClient

from labor_rag.api import app
from labor_rag.chunking import fixed_size


def test_health():
    assert TestClient(app).get("/health").json() == {"status": "ok"}


def test_fixed_size_covers_korean_text():
    text = "근로기준법 제60조 연차 유급휴가. " * 40
    chunks = fixed_size(text, size=100, overlap=10)
    assert chunks[0] == text[:100]
    assert all(len(c) <= 100 for c in chunks)
