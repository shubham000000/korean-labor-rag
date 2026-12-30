"""Embedding models compared in the eval. Both return unit-length 1024-dim vectors."""

import os
from typing import Protocol

import numpy as np

DIM = 1024


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str], *, is_query: bool = False) -> np.ndarray: ...


class BgeM3:
    """BAAI/bge-m3, run locally (open source, multilingual). Needs the `local` extra."""

    name = "bge-m3"

    def __init__(self, batch_size: int = 8, max_seq_length: int = 1024):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer("BAAI/bge-m3", device="cpu")
        self.model.max_seq_length = max_seq_length
        self.batch_size = batch_size

    def embed(self, texts: list[str], *, is_query: bool = False) -> np.ndarray:
        # bge-m3 needs no query instruction prefix
        return self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=len(texts) > 20,
        )


class OpenAIEmbedding:
    """OpenAI text-embedding-3-large, shortened to 1024 dims to match bge-m3."""

    name = "openai-3-large"

    def __init__(self, model: str = "text-embedding-3-large", batch_size: int = 64):
        import httpx

        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("OPENAI_API_KEY is not set")
        self.client = httpx.Client(
            base_url="https://api.openai.com/v1",
            headers={"Authorization": f"Bearer {key}"},
            timeout=60,
        )
        self.model, self.batch_size = model, batch_size

    def embed(self, texts: list[str], *, is_query: bool = False) -> np.ndarray:
        out = []
        for i in range(0, len(texts), self.batch_size):
            r = self.client.post(
                "/embeddings",
                json={
                    "model": self.model,
                    "input": texts[i : i + self.batch_size],
                    "dimensions": DIM,
                },
            )
            r.raise_for_status()
            out.extend(d["embedding"] for d in sorted(r.json()["data"], key=lambda d: d["index"]))
        v = np.asarray(out, dtype=np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)


class GeminiEmbedding:
    """Gemini embeddings via the free-tier API, 1024 dims. Runs anywhere (no PyTorch), so this
    is what the deployed site uses to embed questions."""

    name = "gemini-embed"

    def __init__(self, model: str | None = None, batch_size: int = 50):
        import httpx

        key = os.environ.get("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY is not set")
        self.model = model or os.environ.get("GEMINI_EMBED_MODEL", "gemini-embedding-2")
        self.client = httpx.Client(
            base_url="https://generativelanguage.googleapis.com/v1beta",
            headers={"x-goog-api-key": key},
            timeout=120,
        )
        self.batch_size = batch_size

    def _batch(self, texts: list[str], task: str) -> list[list[float]]:
        import time

        # Ingest can wait out the rate limit; someone waiting for an answer cannot.
        query = task == "RETRIEVAL_QUERY" and len(texts) == 1
        waits = [1, 3] if query else [5, 10, 20, 40, 60]

        body = {
            "requests": [
                {
                    "model": f"models/{self.model}",
                    "content": {"parts": [{"text": t}]},
                    "taskType": task,
                    "outputDimensionality": DIM,
                }
                for t in texts
            ]
        }
        for wait in [*waits, None]:
            r = self.client.post(
                f"/models/{self.model}:batchEmbedContents",
                json=body,
                timeout=10 if query else 120,
            )
            if r.status_code in (429, 500, 503):
                if wait is not None:
                    time.sleep(wait)
                continue
            r.raise_for_status()
            return [e["values"] for e in r.json()["embeddings"]]
        raise RuntimeError("Gemini embedding API still rate-limited")

    def embed(self, texts: list[str], *, is_query: bool = False) -> np.ndarray:
        task = "RETRIEVAL_QUERY" if is_query else "RETRIEVAL_DOCUMENT"
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            out.extend(self._batch(texts[i : i + self.batch_size], task))
        v = np.asarray(out, dtype=np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)


MODELS = {"bge-m3": BgeM3, "gemini-embed": GeminiEmbedding, "openai-3-large": OpenAIEmbedding}


def get(name: str) -> Embedder:
    return MODELS[name]()
