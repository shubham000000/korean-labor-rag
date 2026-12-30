import numpy as np
import pytest

from labor_rag.chunking import Chunk, article_chunks
from labor_rag.corpus import load
from labor_rag.file_index import FileRetriever, save_index


def test_shipped_index_matches_the_laws():
    # fails if the laws or chunking change without re-running scripts/build_index.py
    r = FileRetriever("article", "gemini-embed")
    chunks = article_chunks(load())
    assert [h.content for h in r.chunks.values()] == [c.text for c in chunks]
    assert [tuple(h.article_ids) for h in r.chunks.values()] == [c.article_ids for c in chunks]
    assert r.vectors.shape == (len(chunks), 1024)
    assert np.allclose(np.linalg.norm(r.vectors, axis=1), 1, atol=1e-3)


def test_vector_search_ranks_by_similarity(tmp_path):
    chunks = [Chunk("article", t, (t,)) for t in ("a", "b", "c")]
    save_index(chunks, np.array([[1, 0], [0, 1], [0.6, 0.8]]), "article", "m", tmp_path)
    hits = FileRetriever("article", "m", tmp_path).vector(np.array([0, 1.0]), 2)
    assert [h.content for h in hits] == ["b", "c"]
    assert hits[1].similarity == pytest.approx(0.8)


def test_missing_index_says_what_to_do(tmp_path):
    with pytest.raises(FileNotFoundError, match="build_index"):
        FileRetriever("article", "nope", tmp_path)
