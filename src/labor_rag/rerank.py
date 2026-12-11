"""Cross-encoder reranker: reads question and chunk together, so it judges relevance more
precisely than comparing two separate vectors. Slow, so it only re-orders a short list.
Needs the `local` extra."""

import json
from pathlib import Path

CACHE = Path(__file__).resolve().parents[2] / "data" / "cache" / "rerank_scores.json"


class BgeReranker:
    name = "bge-reranker-v2-m3"

    def __init__(self, max_length: int = 512, cache: Path = CACHE):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder("BAAI/bge-reranker-v2-m3", max_length=max_length, device="cpu")
        self.cache_path = cache
        self.cache: dict[str, float] = json.loads(cache.read_text()) if cache.exists() else {}

    def scores(self, question: str, texts: list[str]) -> list[float]:
        keys = [f"{question}\x00{t}" for t in texts]
        todo = [(k, t) for k, t in zip(keys, texts, strict=True) if k not in self.cache]
        if todo:
            new = self.model.predict([(question, t) for _, t in todo], batch_size=4)
            self.cache.update({k: float(s) for (k, _), s in zip(todo, new, strict=True)})
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps(self.cache, ensure_ascii=False))
        return [self.cache[k] for k in keys]
