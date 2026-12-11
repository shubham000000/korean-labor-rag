"""Write chunks to Supabase and search them."""

from dataclasses import dataclass

import numpy as np

from labor_rag.chunking import Chunk
from labor_rag.corpus import Article


@dataclass
class Hit:
    chunk_id: int
    article_ids: list[str]
    content: str
    similarity: float


def replace_run(
    conn, articles: list[Article], chunks: list[Chunk], vectors: np.ndarray, model: str
):
    """Store one (chunk method, embedding model) run, replacing any earlier copy of it."""
    method = chunks[0].method
    with conn.transaction():
        doc_ids = {}
        for law, url in dict.fromkeys((a.law, a.source_url) for a in articles):
            row = conn.execute("select id from documents where title = %s", (law,)).fetchone()
            if not row:
                row = conn.execute(
                    "insert into documents (title, source_url, lang) values (%s, %s, 'ko') returning id",
                    (law, url),
                ).fetchone()
            doc_ids[law] = row[0]
        conn.execute(
            "delete from chunks where chunk_method = %s and embedding_model = %s", (method, model)
        )
        law_of = {a.id: a.law for a in articles}
        with conn.cursor() as cur:
            cur.executemany(
                """insert into chunks
                   (document_id, chunk_method, embedding_model, article, article_ids, content, embedding)
                   values (%s, %s, %s, %s, %s, %s, %s)""",
                [
                    (
                        doc_ids[law_of[c.article_ids[0]]],
                        method,
                        model,
                        c.article_ids[0],
                        list(c.article_ids),
                        c.text,
                        v,
                    )
                    for c, v in zip(chunks, vectors, strict=True)
                ],
            )


def search(conn, query_vec: np.ndarray, method: str, model: str, k: int = 5) -> list[Hit]:
    rows = conn.execute(
        "select id, article_ids, content, similarity from match_chunks(%s, %s, %s, %s)",
        (query_vec, method, model, k),
    ).fetchall()
    return [Hit(*r) for r in rows]


def load_chunks(conn, method: str, model: str) -> list[Hit]:
    rows = conn.execute(
        "select id, article_ids, content from chunks"
        " where chunk_method = %s and embedding_model = %s order by id",
        (method, model),
    ).fetchall()
    return [Hit(r[0], r[1], r[2], 0.0) for r in rows]
