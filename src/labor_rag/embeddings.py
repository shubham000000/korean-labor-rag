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


MODELS = {"bge-m3": BgeM3, "openai-3-large": OpenAIEmbedding}


def get(name: str) -> Embedder:
    return MODELS[name]()
