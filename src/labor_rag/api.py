"""Web API and chat page.

    uvicorn labor_rag.api:app --port 8000      # then open http://localhost:8000

GET  /          chat page
POST /ask       {"question": "..."} -> cited answer
POST /feedback  {"query_id": 1, "helpful": true, "comment": "..."}
GET  /health
"""

import logging
import os
import re
import threading
import time
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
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

# Where chunks are searched. "file": the index shipped with the app, so answers do not depend on a
# database being awake. "supabase": pgvector.
SEARCH_BACKEND = os.environ.get(
    "SEARCH_BACKEND", "file" if EMBED_MODEL == "gemini-embed" else "supabase"
)
ANSWER_BUDGET_S = 45  # total time for the answer model, including fallbacks
LOG_RETRY_S = 300  # after a failed log write, leave the database alone for this long

log = logging.getLogger("labor_rag")

app = FastAPI(title="Korean Labor Law Assistant", version="0.2.0")
app.add_middleware(
    CORSMiddleware,  # the GitHub Pages copy of the chat page calls this API from another domain
    allow_origins=os.environ.get("ALLOWED_ORIGINS", "https://shubham000000.github.io").split(","),
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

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
            from labor_rag.file_index import FileRetriever
            from labor_rag.retrieve import Retriever

            try:
                _state["embedder"] = embeddings.get(EMBED_MODEL)
                if SEARCH_BACKEND == "file":
                    _state["retriever"] = FileRetriever(METHOD, EMBED_MODEL)
                else:
                    _state["retriever"] = Retriever(db.connect(), METHOD, EMBED_MODEL)
                _state.pop("error", None)
            except Exception as e:
                _state["error"] = _safe(e)
                raise HTTPException(503, f"Search engine failed to start: {_state['error']}") from e
    return _state["embedder"], _state["retriever"]


def _save_log(values: tuple) -> int | None:
    """Store the question and answer. Logging is optional: if the database is missing or down,
    the user still gets the answer, just without the feedback buttons."""
    if not os.environ.get("DATABASE_URL") or time.monotonic() < _state.get("log_retry_at", 0):
        return None
    try:
        with db.connect(timeout_s=3) as conn:
            return conn.execute(
                """insert into query_logs (question, lang, answer, chunk_ids, chunk_method,
                       embedding_model, latency_ms, input_tokens, output_tokens, cost_usd)
                   values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s) returning id""",
                values,
            ).fetchone()[0]
    except Exception as e:  # noqa: BLE001 - whatever breaks here must not lose the answer
        _state["log_retry_at"] = time.monotonic() + LOG_RETRY_S
        log.warning("Question not logged: %s", _safe(e))
        return None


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


@app.get("/health", response_model=None)
def health() -> JSONResponse:
    """200 only if the search engine works, so an uptime monitor notices a broken site."""
    out = {
        "status": "ok",
        "embedding_model": EMBED_MODEL,
        "retrieval": RETRIEVAL,
        "search_backend": SEARCH_BACKEND,
        # only whether they are set, never their values
        "database_url_set": bool(os.environ.get("DATABASE_URL")),
        "gemini_key_set": bool(os.environ.get("GEMINI_API_KEY")),
    }
    try:
        _engine()
    except HTTPException:
        return JSONResponse({**out, "status": "error", "error": _state["error"]}, 503)
    return JSONResponse(out)


@app.post("/ask")
def ask(body: AskIn) -> dict:
    from labor_rag.answer import answer_gemini

    t0 = time.time()
    embedder, retriever = _engine()
    q = body.question.strip()
    try:
        qvec = embedder.embed([q], is_query=True)[0]
    except Exception as e:
        raise HTTPException(503, f"The search model is unavailable right now: {_safe(e)}") from e
    try:
        hits = retriever.vector(qvec, K) if RETRIEVAL == "vector" else retriever.hybrid(q, qvec, K)
    except Exception as e:
        raise HTTPException(503, f"Search is unavailable right now: {_safe(e)}") from e
    try:
        a = answer_gemini(q, hits, budget_s=ANSWER_BUDGET_S)
    except Exception as e:
        raise HTTPException(503, f"The answer model is unavailable right now: {_safe(e)}") from e
    latency_ms = int((time.time() - t0) * 1000)
    query_id = _save_log(
        (
            q,
            "ko" if re.search(r"[가-힣]", q) else "en",
            a.text,
            [h.chunk_id for h in hits],
            METHOD,
            EMBED_MODEL,
            latency_ms,
            a.input_tokens,
            a.output_tokens,
            a.cost_usd,
        )
    )

    cited_docs = {c["document"] for c in a.citations}
    return {
        "query_id": query_id,  # null when the question was not logged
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
        "model": a.model,
        "latency_ms": latency_ms,
    }


@app.post("/feedback")
def feedback(body: FeedbackIn) -> dict[str, bool]:
    try:
        with db.connect(timeout_s=3) as conn:
            if not conn.execute(
                "select 1 from query_logs where id = %s", (body.query_id,)
            ).fetchone():
                raise HTTPException(404, "Unknown query_id")
            conn.execute(
                "insert into feedback (query_id, helpful, comment) values (%s, %s, %s)",
                (body.query_id, body.helpful, body.comment),
            )
    except HTTPException:
        raise
    except Exception as e:
        log.warning("Feedback not saved: %s", _safe(e))
        raise HTTPException(503, "Feedback cannot be saved right now") from e
    return {"ok": True}
