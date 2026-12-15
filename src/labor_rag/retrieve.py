"""Retrieval modes compared in the eval: vector, keyword, hybrid, hybrid + rerank."""

import contextlib
from dataclasses import dataclass

import numpy as np
import psycopg

from labor_rag import db
from labor_rag.keyword import BM25, tokenize
from labor_rag.store import Hit, load_chunks, search


def rrf(rankings: list[list[int]], k: int = 60) -> list[int]:
    """Reciprocal rank fusion: merge ranked id lists without comparing their raw scores."""
    score: dict[int, float] = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking, 1):
            score[cid] = score.get(cid, 0.0) + 1 / (k + rank)
    return sorted(score, key=lambda c: -score[c])


@dataclass
class Retriever:
    conn: object
    method: str
    model: str
    pool: int = 20  # candidates taken from each retriever before fusing / reranking

    def __post_init__(self):
        self.chunks = {h.chunk_id: h for h in load_chunks(self.conn, self.method, self.model)}
        self.ids = list(self.chunks)
        self._bm25: BM25 | None = None

    @property
    def bm25(self) -> BM25:
        # built on first keyword search only: vector-only serving never loads the Korean tokenizer
        if self._bm25 is None:
            self._bm25 = BM25([tokenize(self.chunks[i].content) for i in self.ids])
        return self._bm25

    def vector(self, qvec: np.ndarray, k: int) -> list[Hit]:
        try:
            return search(self.conn, qvec, self.method, self.model, k=k)
        except psycopg.OperationalError:
            # the Supabase pooler sometimes drops connections; reconnect once and retry
            with contextlib.suppress(psycopg.Error):
                self.conn.close()
            self.conn = db.connect()
            return search(self.conn, qvec, self.method, self.model, k=k)

    def keyword(self, question: str, k: int) -> list[Hit]:
        return [self.chunks[self.ids[i]] for i in self.bm25.top(tokenize(question), k)]

    def hybrid(self, question: str, qvec: np.ndarray, k: int) -> list[Hit]:
        v = [h.chunk_id for h in self.vector(qvec, self.pool)]
        kw = [h.chunk_id for h in self.keyword(question, self.pool)]
        return [self.chunks[c] for c in rrf([v, kw])[:k]]

    def rerank(self, question: str, hits: list[Hit], reranker, k: int) -> list[Hit]:
        s = reranker.scores(question, [h.content for h in hits])
        return [h for _, h in sorted(zip(s, hits, strict=True), key=lambda x: -x[0])][:k]
