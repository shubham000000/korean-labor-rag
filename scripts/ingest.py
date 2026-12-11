"""Chunk the laws, embed the chunks and store them in Supabase.

python scripts/ingest.py --model bge-m3            # both chunking methods
python scripts/ingest.py --model openai-3-large --method article
"""

import argparse
import time
from pathlib import Path

import numpy as np

from labor_rag import corpus, db, embeddings
from labor_rag.chunking import METHODS
from labor_rag.store import replace_run

CACHE = Path(__file__).resolve().parents[1] / "data" / "cache"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=list(embeddings.MODELS), default="bge-m3")
    p.add_argument("--method", choices=[*METHODS, "all"], default="all")
    args = p.parse_args()

    articles = corpus.load()
    methods = list(METHODS) if args.method == "all" else [args.method]
    embedder = None
    for method in methods:
        chunks = METHODS[method](articles)
        cache = CACHE / f"{method}__{args.model}.npy"
        if cache.exists() and np.load(cache).shape[0] == len(chunks):
            vectors = np.load(cache)
            print(f"{method} × {args.model}: using cached vectors ({cache.name})")
        else:
            embedder = embedder or embeddings.get(args.model)
            t0 = time.time()
            vectors = embedder.embed([c.text for c in chunks])
            CACHE.mkdir(parents=True, exist_ok=True)
            np.save(cache, vectors)  # embedding is slow; never lose it to a DB error
            print(
                f"{method} × {args.model}: {len(chunks)} chunks embedded in {time.time() - t0:.0f}s"
            )
        # connect only now: the pooler drops connections left idle during long embedding runs
        with db.connect() as conn:
            replace_run(conn, articles, chunks, vectors, args.model)
        print(f"{method} × {args.model}: stored in Supabase")


if __name__ == "__main__":
    main()
