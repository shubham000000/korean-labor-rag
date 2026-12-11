"""Retrieval eval: for each question, is a source article in the top k chunks?

    python scripts/eval_retrieval.py --model bge-m3

Writes eval/results/retrieval_<model>.md, including every miss.
"""

import argparse
import json
import time
from pathlib import Path

from labor_rag import db, embeddings
from labor_rag.chunking import METHODS
from labor_rag.store import search

ROOT = Path(__file__).resolve().parents[1]
K = 5


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=list(embeddings.MODELS), default="bge-m3")
    args = p.parse_args()

    questions = [json.loads(x) for x in (ROOT / "eval/questions.jsonl").open()]
    answerable = [q for q in questions if q["sources"]]
    embedder = embeddings.get(args.model)
    t0 = time.time()
    qvecs = embedder.embed([q["question"] for q in answerable], is_query=True)
    embed_ms = (time.time() - t0) * 1000 / len(answerable)

    rows, misses = [], []
    with db.connect() as conn:
        for method in METHODS:
            stats = {"ko": [], "en": []}
            for q, v in zip(answerable, qvecs, strict=True):
                t = time.time()
                hits = search(conn, v, method, args.model, k=K)
                search_ms = (time.time() - t) * 1000
                ranks = [i for i, h in enumerate(hits, 1) if set(h.article_ids) & set(q["sources"])]
                found = {s for h in hits for s in h.article_ids} & set(q["sources"])
                stats[q["lang"]].append(
                    {
                        "hit1": bool(ranks and ranks[0] == 1),
                        "hit5": bool(ranks),
                        "rr": 1 / ranks[0] if ranks else 0.0,
                        "all": found == set(q["sources"]),
                        "ms": search_ms,
                    }
                )
                if not ranks:
                    got = ", ".join(sorted({a for h in hits[:3] for a in h.article_ids})[:4])
                    misses.append(
                        f"| {method} | {q['id']} | {q['question']} | {', '.join(q['sources'])} | {got} |"
                    )
            for lang in ("ko", "en", "all"):
                s = stats["ko"] + stats["en"] if lang == "all" else stats[lang]
                n = len(s)
                rows.append(
                    f"| {method} | {lang} | {n} | {sum(x['hit1'] for x in s) / n:.0%} "
                    f"| {sum(x['hit5'] for x in s) / n:.0%} | {sum(x['rr'] for x in s) / n:.2f} "
                    f"| {sum(x['all'] for x in s) / n:.0%} | {sorted(x['ms'] for x in s)[n // 2]:.0f} |"
                )

    out = ROOT / f"eval/results/retrieval_{args.model}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        f"# Retrieval eval: {args.model}\n\n"
        f"{len(answerable)} answerable questions (the 2 out-of-scope ones are scored later, at the answer step).\n"
        f"A hit means a chunk citing one of the question's source articles is in the top {K}.\n"
        f"`all sources` = every source article of the question appears in the top {K}.\n"
        f"Query embedding on this machine: {embed_ms:.0f} ms/question.\n\n"
        "| chunking | lang | n | hit@1 | hit@5 | MRR | all sources@5 | search ms (p50) |\n"
        "|---|---|---|---|---|---|---|---|\n" + "\n".join(rows) + "\n\n"
        f"## Misses (no source article in top {K})\n\n"
        "| chunking | id | question | expected | top-3 retrieved |\n|---|---|---|---|---|\n"
        + ("\n".join(misses) or "| none | | | | |")
        + "\n"
    )
    print(out.read_text())


if __name__ == "__main__":
    main()
