"""Web API and chat page.

    uvicorn labor_rag.api:app --port 8000      # then open http://localhost:8000

GET  /          chat page
POST /ask       {"question": "..."} -> cited answer
POST /feedback  {"query_id": 1, "helpful": true, "comment": "..."}
GET  /health
"""

import contextlib
import os
import re
import threading
import time
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from labor_rag import db

load_dotenv()

STATIC = Path(__file__).parent / "static"
# gemini-embed works anywhere (no PyTorch), so it is the default and what Vercel uses.
# Set EMBED_MODEL=bge-m3 to use the local model instead.
METHOD, K = "article", 5
EMBED_MODEL = os.environ.get("EMBED_MODEL", "gemini-embed")
# Eval (eval/results/retrieval_gemini-embed.md): with Gemini embeddings, vector-only search beats
# hybrid (hit@1 87% vs 79%). With bge-m3, hybrid is better (71% vs 68%).
RETRIEVAL = os.environ.get("RETRIEVAL", "vector" if EMBED_MODEL == "gemini-embed" else "hybrid")

app = FastAPI(title="Korean Labor Law Assistant", version="0.1.0")

_state: dict = {}
_lock = threading.Lock()


def _safe(e: Exception) -> str:
    """Error text that is safe to show: connection strings and keys removed."""
    msg = re.sub(r"postgres(ql)?://\S+", "postgresql://***", str(e))
    msg = re.sub(r"(AIza|AQ\.|sk-)[\w.-]+", "***", msg)
    return f"{type(e).__name__}: {msg[:300]}"


def _engine():
    """Load the embedder and the chunk list once per server instance."""
    with _lock:
        if "retriever" not in _state:
            from labor_rag import embeddings
            from labor_rag.retrieve import Retriever

            try:
                _state["embedder"] = embeddings.get(EMBED_MODEL)
                _state["retriever"] = Retriever(db.connect(), METHOD, EMBED_MODEL)
                _state.pop("error", None)
            except Exception as e:
                _state["error"] = _safe(e)
                raise HTTPException(503, f"Search engine failed to start: {_state['error']}") from e
    return _state["embedder"], _state["retriever"]


@app.on_event("startup")
def _warm_up() -> None:
    def run() -> None:
        with contextlib.suppress(HTTPException):
            _engine()

    threading.Thread(target=run, daemon=True).start()


def law_url(article_id: str) -> str:
    law, _, art = article_id.rpartition(" ")
    return f"https://www.law.go.kr/법령/{law.replace(' ', '')}/{art}"


class AskIn(BaseModel):
    question: str = Field(min_length=2, max_length=500)


class FeedbackIn(BaseModel):
    query_id: int
    helpful: bool
    comment: str | None = Field(default=None, max_length=1000)


@app.get("/")
def page() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health() -> dict:
    engine = "ready" if "retriever" in _state else ("error" if "error" in _state else "loading")
    out = {
        "status": "ok",
        "engine": engine,
        "embedding_model": EMBED_MODEL,
        "retrieval": RETRIEVAL,
        # only whether they are set, never their values
        "database_url_set": bool(os.environ.get("DATABASE_URL")),
        "gemini_key_set": bool(os.environ.get("GEMINI_API_KEY")),
    }
    if "error" in _state:
        out["error"] = _state["error"]
    return out


@app.post("/ask")
def ask(body: AskIn) -> dict:
    from labor_rag.answer import ANSWERERS, LLM_NAMES

    t0 = time.time()
    embedder, retriever = _engine()
    q = body.question.strip()
    qvec = embedder.embed([q], is_query=True)[0]
    hits = retriever.vector(qvec, K) if RETRIEVAL == "vector" else retriever.hybrid(q, qvec, K)
    try:
        a = ANSWERERS["gemini"](q, hits)
    except Exception as e:
        raise HTTPException(503, f"The answer model is unavailable right now: {e}") from e
    latency_ms = int((time.time() - t0) * 1000)
    lang = "ko" if re.search(r"[가-힣]", q) else "en"

    try:
        conn = db.connect()
    except Exception as e:
        raise HTTPException(503, f"Database unavailable: {_safe(e)}") from e
    with conn:
        query_id = conn.execute(
            """insert into query_logs (question, lang, answer, chunk_ids, chunk_method,
                   embedding_model, latency_ms, input_tokens, output_tokens, cost_usd)
               values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s) returning id""",
            (
                q,
                lang,
                a.text,
                [h.chunk_id for h in hits],
                METHOD,
                EMBED_MODEL,
                latency_ms,
                a.input_tokens,
                a.output_tokens,
                a.cost_usd,
            ),
        ).fetchone()[0]

    cited_docs = {c["document"] for c in a.citations}
    return {
        "query_id": query_id,
        "answer": a.text,
        "refused": a.refused,
        "sources": [
            {
                "n": i,
                "articles": [{"id": aid, "url": law_url(aid)} for aid in h.article_ids],
                "text": h.content,
                "cited": (i - 1) in cited_docs,
            }
            for i, h in enumerate(hits, 1)
        ],
        "model": LLM_NAMES["gemini"],
        "latency_ms": latency_ms,
    }


@app.post("/feedback")
def feedback(body: FeedbackIn) -> dict[str, bool]:
    with db.connect() as conn:
        if not conn.execute("select 1 from query_logs where id = %s", (body.query_id,)).fetchone():
            raise HTTPException(404, "Unknown query_id")
        conn.execute(
            "insert into feedback (query_id, helpful, comment) values (%s, %s, %s)",
            (body.query_id, body.helpful, body.comment),
        )
    return {"ok": True}
