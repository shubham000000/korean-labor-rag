"""Chunk the laws, embed the chunks and store them in Supabase.

python scripts/ingest.py --model bge-m3            # both chunking methods
python scripts/ingest.py --model openai-3-large --method article
"""

import argparse
import time

from labor_rag import corpus, db, embeddings
from labor_rag.chunking import METHODS
from labor_rag.store import replace_run


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=list(embeddings.MODELS), default="bge-m3")
    p.add_argument("--method", choices=[*METHODS, "all"], default="all")
    args = p.parse_args()

    articles = corpus.load()
    embedder = embeddings.get(args.model)
    methods = list(METHODS) if args.method == "all" else [args.method]
    with db.connect() as conn:
        for method in methods:
            chunks = METHODS[method](articles)
            t0 = time.time()
            vectors = embedder.embed([c.text for c in chunks])
            secs = time.time() - t0
            replace_run(conn, articles, chunks, vectors, args.model)
            print(
                f"{method} × {args.model}: {len(chunks)} chunks embedded in {secs:.0f}s and stored"
            )


if __name__ == "__main__":
    main()
