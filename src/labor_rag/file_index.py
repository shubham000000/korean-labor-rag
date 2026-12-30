"""Vector search over a file shipped with the app: no database needed to answer questions.

The corpus is only a few hundred chunks, so comparing a question with every vector takes well
under a millisecond, and the ranking is the same cosine similarity pgvector uses.
Rebuild with `python scripts/build_index.py` whenever the laws, chunking or embeddings change.
"""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from labor_rag.chunking import Chunk
from labor_rag.retrieve import Retriever
from labor_rag.store import Hit

INDEX_DIR = Path(__file__).parent / "index"


def save_index(
    chunks: list[Chunk], vectors: np.ndarray, method: str, model: str, folder: Path = INDEX_DIR
) -> None:
    if len(chunks) != len(vectors):
        raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / f"{method}__{model}.npy", vectors.astype(np.float32))
    rows = [{"article_ids": list(c.article_ids), "content": c.text} for c in chunks]
    (folder / f"{method}__{model}.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=0) + "\n", encoding="utf-8"
    )


class FileRetriever(Retriever):
    """Same interface as Retriever (vector, keyword, hybrid), reading files instead of Postgres."""

    def __init__(self, method: str, model: str, folder: Path = INDEX_DIR, pool: int = 20):
        path = folder / f"{method}__{model}.json"
        if not path.exists():
            raise FileNotFoundError(f"No search index for {method} + {model}: run build_index.py")
        self.conn, self.method, self.model, self.pool = None, method, model, pool
        self.vectors = np.load(path.with_suffix(".npy"))
        rows = json.loads(path.read_text(encoding="utf-8"))
        if len(rows) != len(self.vectors):
            raise ValueError(f"Broken index: {len(rows)} chunks, {len(self.vectors)} vectors")
        self.ids = list(range(1, len(rows) + 1))
        self.chunks = {
            i: Hit(i, r["article_ids"], r["content"], 0.0)
            for i, r in zip(self.ids, rows, strict=True)
        }
        self._bm25 = None

    def vector(self, qvec: np.ndarray, k: int) -> list[Hit]:
        similarity = self.vectors @ qvec  # both sides are unit length, so this is the cosine
        best = np.argsort(-similarity, kind="stable")[:k]
        return [replace(self.chunks[self.ids[i]], similarity=float(similarity[i])) for i in best]
