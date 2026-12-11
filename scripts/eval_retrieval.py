"""Retrieval eval: for each question, is a source article among the top k chunks?

    python scripts/eval_retrieval.py --model bge-m3            # vector, keyword, hybrid
    python scripts/eval_retrieval.py --model bge-m3 --rerank   # + hybrid with reranker

Writes eval/results/retrieval_<model>.md, including every miss.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from labor_rag import db, embeddings
from labor_rag.chunking import METHODS
from labor_rag.retrieve import Retriever

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "cache"
K = 5
RERANK_POOL = 10  # reranker reads this many hybrid candidates (CPU cost grows with it)


def question_vectors(model: str, questions: list[str]) -> np.ndarray:
    path = CACHE / f"questions__{model}.npy"
    if path.exists():
        v = np.load(path)
        if v.shape[0] == len(questions):
            return v
    v = embeddings.get(model).embed(questions, is_query=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(path, v)
    return v


def score(hits, sources: list[str]) -> dict:
    ranks = [i for i, h in enumerate(hits, 1) if set(h.article_ids) & set(sources)]
    found = {a for h in hits for a in h.article_ids} & set(sources)
    return {
        "hit1": bool(ranks and ranks[0] == 1),
        "hit5": bool(ranks),
        "rr": 1 / ranks[0] if ranks else 0.0,
        "all": found == set(sources),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=list(embeddings.MODELS), default="bge-m3")
    p.add_argument("--rerank", action="store_true")
    args = p.parse_args()

    questions = [json.loads(x) for x in (ROOT / "eval/questions.jsonl").open()]
    qs = [q for q in questions if q["sources"]]
    qvecs = question_vectors(args.model, [q["question"] for q in qs])
    reranker = None
    if args.rerank:
        from labor_rag.rerank import BgeReranker

        reranker = BgeReranker()

    modes = ["vector", "keyword", "hybrid"] + (["hybrid+rerank"] if reranker else [])
    results: dict[tuple[str, str], list[tuple[dict, dict, list]]] = {}
    timing: dict[str, list[float]] = {m: [] for m in modes}
    with db.connect() as conn:
        for method in METHODS:
            r = Retriever(conn, method, args.model)
            for q, v in zip(qs, qvecs, strict=True):
                runs = {}
                t = time.time()
                runs["vector"] = r.vector(v, K)
                timing["vector"].append(time.time() - t)
                t = time.time()
                runs["keyword"] = r.keyword(q["question"], K)
                timing["keyword"].append(time.time() - t)
                t = time.time()
                runs["hybrid"] = r.hybrid(q["question"], v, K)
                timing["hybrid"].append(time.time() - t)
                if reranker:
                    t = time.time()
                    pool = r.hybrid(q["question"], v, RERANK_POOL)
                    runs["hybrid+rerank"] = r.rerank(q["question"], pool, reranker, K)
                    timing["hybrid+rerank"].append(time.time() - t)
                for mode, hits in runs.items():
                    results.setdefault((method, mode), []).append(
                        (q, score(hits, q["sources"]), hits)
                    )
            print(f"{method}: done")

    def pct(rows, key):
        return f"{sum(s[key] for _, s, _ in rows) / len(rows):.0%}"

    table = []
    for (method, mode), rows in results.items():
        ko = [x for x in rows if x[0]["lang"] == "ko"]
        en = [x for x in rows if x[0]["lang"] == "en"]
        mrr = sum(s["rr"] for _, s, _ in rows) / len(rows)
        table.append(
            f"| {method} | {mode} | {pct(rows, 'hit1')} | {pct(rows, 'hit5')} | {mrr:.2f} "
            f"| {pct(rows, 'all')} | {pct(ko, 'hit1')} / {pct(en, 'hit1')} "
            f"| {pct(ko, 'hit5')} / {pct(en, 'hit5')} |"
        )
    speed = " · ".join(f"{m} {np.median(ts) * 1000:.0f} ms" for m, ts in timing.items())

    misses = []
    for (method, mode), rows in results.items():
        ids = [q["id"] for q, s, _ in rows if not s["hit5"]]
        misses.append(f"| {method} | {mode} | {len(ids)} | {', '.join(ids) or '-'} |")

    best = max(results, key=lambda k: (sum(s["rr"] for _, s, _ in results[k]), k[1]))
    detail = []
    for q, s, hits in results[best]:
        if not s["hit5"]:
            got = ", ".join(dict.fromkeys(a for h in hits[:3] for a in h.article_ids))
            detail.append(f"| {q['id']} | {q['question']} | {', '.join(q['sources'])} | {got} |")

    out = ROOT / f"eval/results/retrieval_{args.model}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        f"# Retrieval eval: {args.model}\n\n"
        f"{len(qs)} answerable questions (19 Korean, 19 English). The 2 out-of-scope questions are "
        "scored at the answer step.\n\n"
        f"- **hit@1 / hit@5**: a chunk citing a source article is ranked 1st / in the top {K}.\n"
        "- **MRR**: 1 ÷ rank of the first correct chunk, averaged (1.0 = always first).\n"
        f"- **all sources@5**: every source article of the question is in the top {K}.\n"
        "- `fixed` chunks span 2.35 articles on average, so they get more chances to count as a hit, "
        "but give less precise citations.\n"
        "- keyword = Kiwi nouns + 2-character pieces, BM25. hybrid = reciprocal rank fusion of "
        f"vector top-20 and keyword top-20. rerank = bge-reranker-v2-m3 over the hybrid top-{RERANK_POOL}.\n\n"
        "| chunking | mode | hit@1 | hit@5 | MRR | all sources@5 | hit@1 ko / en | hit@5 ko / en |\n"
        "|---|---|---|---|---|---|---|---|\n" + "\n".join(table) + "\n\n"
        f"Median time per question on this machine (excluding query embedding): {speed}.\n\n"
        f"## Misses (no source article in top {K})\n\n"
        "| chunking | mode | misses | question ids |\n|---|---|---|---|\n"
        + "\n".join(misses)
        + "\n\n"
        f"### Misses of the best setup: {best[0]} + {best[1]}\n\n"
        "| id | question | expected | top-3 retrieved |\n|---|---|---|---|\n"
        + ("\n".join(detail) or "| none | | | |")
        + "\n"
    )
    print(out.read_text())


if __name__ == "__main__":
    main()
