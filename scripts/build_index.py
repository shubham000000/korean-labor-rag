"""Build the search files the live site uses (src/labor_rag/index/), without a database.

python scripts/build_index.py

Embeddings are cached in data/cache/. If you change the laws or the chunking, delete the cached
file first so the new text is embedded again.
"""

import argparse

import numpy as np
from ingest import CACHE

from labor_rag import corpus, embeddings
from labor_rag.chunking import METHODS
from labor_rag.file_index import INDEX_DIR, save_index


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=list(embeddings.MODELS), default="gemini-embed")
    p.add_argument("--method", choices=list(METHODS), default="article")
    args = p.parse_args()

    chunks = METHODS[args.method](corpus.load())
    cache = CACHE / f"{args.method}__{args.model}.npy"
    if cache.exists() and np.load(cache).shape[0] == len(chunks):
        vectors = np.load(cache)
        print(f"using cached vectors ({cache.name})")
    else:
        vectors = embeddings.get(args.model).embed([c.text for c in chunks])
        CACHE.mkdir(parents=True, exist_ok=True)
        np.save(cache, vectors)
    save_index(chunks, vectors, args.method, args.model)
    print(f"{len(chunks)} chunks written to {INDEX_DIR}")


if __name__ == "__main__":
    main()
