"""Answer eval: an LLM answers all 40 questions from the best retrieval setup, then the same
LLM grades each answer against the expected answer.

    python scripts/eval_answers.py                # what the live site runs: Gemini embeddings,
                                                  # article chunks, vector search, Gemini answers
    python scripts/eval_answers.py --limit 3      # quick smoke test
    python scripts/eval_answers.py --llm claude   # Claude: costs money (about US$1-3 for all 40)

Writes eval/results/answers_<llm>.md and .jsonl.
"""

import argparse
import contextlib
import json
import statistics
import time
from pathlib import Path

import numpy as np

from labor_rag import db, embeddings, gemini
from labor_rag.answer import ANSWERERS, LLM_NAMES
from labor_rag.file_index import FileRetriever
from labor_rag.retrieve import Retriever

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "cache"
K = 5

GRADER = """You grade answers from a Korean labor-law assistant against a reference answer.

Question: {question}
Reference answer: {reference}
Assistant's answer: {answer}

"correct" is true if the assistant's answer states the key facts of the reference (numbers,
deadlines, conditions) without contradicting it. Extra correct detail is fine. Missing the main
fact, a wrong number, or a contradiction is incorrect. Language does not matter."""

GRADE_SCHEMA = {
    "type": "object",
    "properties": {"correct": {"type": "boolean"}, "reason": {"type": "string"}},
    "required": ["correct", "reason"],
    "additionalProperties": False,
}


def grade(llm: str, q: dict, text: str) -> dict:
    prompt = GRADER.format(question=q["question"], reference=q["answer"], answer=text)
    if llm == "gemini":
        schema = {
            "type": "OBJECT",
            "properties": {"correct": {"type": "BOOLEAN"}, "reason": {"type": "STRING"}},
            "required": ["correct", "reason"],
        }
        data, _ = gemini.generate_json(prompt, schema)
        data["cost_usd"] = 0.0
        return data
    import anthropic

    r = anthropic.Anthropic().messages.create(
        model=LLM_NAMES["claude"],
        max_tokens=2000,
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": GRADE_SCHEMA}},
        messages=[{"role": "user", "content": prompt}],
    )
    data = json.loads(next(b.text for b in r.content if b.type == "text"))
    data["cost_usd"] = (r.usage.input_tokens * 4 + r.usage.output_tokens * 20) / 1e6
    return data


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=list(embeddings.MODELS), default="gemini-embed")
    p.add_argument("--retrieval", choices=["vector", "hybrid"], default="vector")
    p.add_argument("--method", default="article")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--llm", choices=list(ANSWERERS), default="gemini")
    p.add_argument(
        "--pause", type=float, default=4.0, help="seconds between calls (free-tier limits)"
    )
    args = p.parse_args()

    questions = [json.loads(x) for x in (ROOT / "eval/questions.jsonl").open()]
    if args.limit:
        questions = questions[: args.limit]
    vec_path = CACHE / f"questions_all__{args.model}.npy"
    all_q = [json.loads(x)["question"] for x in (ROOT / "eval/questions.jsonl").open()]
    if vec_path.exists():
        vecs = np.load(vec_path)
    else:
        vecs = embeddings.get(args.model).embed(all_q, is_query=True)
        np.save(vec_path, vecs)
    vec_of = dict(zip(all_q, vecs, strict=True))

    answer = ANSWERERS[args.llm]
    rows = []
    # like the live site: the shipped index when there is one, otherwise Supabase
    use_file = args.model == "gemini-embed" and args.method == "article"
    with contextlib.nullcontext() if use_file else db.connect() as conn:
        r = (
            FileRetriever(args.method, args.model)
            if use_file
            else Retriever(conn, args.method, args.model)
        )
        for q in questions:
            v = vec_of[q["question"]]
            hits = r.vector(v, K) if args.retrieval == "vector" else r.hybrid(q["question"], v, K)
            a = answer(q["question"], hits)
            time.sleep(args.pause)
            in_scope = bool(q["sources"])
            g = grade(args.llm, q, a.text) if in_scope and not a.refused else None
            if g:
                time.sleep(args.pause)
            rows.append(
                {
                    "id": q["id"],
                    "lang": q["lang"],
                    "in_scope": in_scope,
                    "question": q["question"],
                    "expected": q["answer"],
                    "sources": q["sources"],
                    "retrieved": [h.article_ids for h in hits],
                    "answer": a.text,
                    "cited": a.cited_articles,
                    "refused": a.refused,
                    "stop_reason": a.stop_reason,
                    "correct": g["correct"] if g else None,
                    "grader_reason": g["reason"] if g else None,
                    "citation_ok": bool(set(a.cited_articles) & set(q["sources"])),
                    "citation_precision": (
                        len([c for c in a.cited_articles if c in q["sources"]])
                        / len(a.cited_articles)
                        if a.cited_articles
                        else 0.0
                    ),
                    "latency_s": round(a.latency_s, 2),
                    "cost_usd": round(a.cost_usd, 5),
                    "grader_cost_usd": round(g["cost_usd"], 5) if g else 0.0,
                }
            )
            print(
                f"{q['id']}: refused={a.refused} correct={rows[-1]['correct']} {a.latency_s:.1f}s"
            )

    out = ROOT / "eval/results"
    out.mkdir(parents=True, exist_ok=True)
    with (out / f"answers_{args.llm}.jsonl").open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    ins = [x for x in rows if x["in_scope"]]
    oos = [x for x in rows if not x["in_scope"]]

    def pct(xs, key):
        return f"{sum(bool(x[key]) for x in xs) / len(xs):.0%}" if xs else "-"

    lat = [x["latency_s"] for x in rows]
    lines = [
        f"# Answer eval: {LLM_NAMES[args.llm]}, {args.method} chunks + {args.retrieval} retrieval ({args.model})\n",
        f"{len(ins)} in-scope and {len(oos)} out-of-scope questions; top {K} chunks per question.\n",
        "| metric | all | ko | en |",
        "|---|---|---|---|",
    ]
    for label, key, xs in [
        ("answer correct (grader)", "correct", ins),
        ("cites a source article", "citation_ok", ins),
        ("wrongly refused", "refused", ins),
        ("correctly refused out-of-scope", "refused", oos),
    ]:
        ko = [x for x in xs if x["lang"] == "ko"]
        en = [x for x in xs if x["lang"] == "en"]
        lines.append(f"| {label} | {pct(xs, key)} | {pct(ko, key)} | {pct(en, key)} |")
    prec = statistics.mean(x["citation_precision"] for x in ins if x["cited"]) if ins else 0
    total = sum(x["cost_usd"] for x in rows)
    lines += [
        "",
        (
            f"- Citation precision (share of cited articles that are expected sources): {prec:.0%}. "
            "Low precision is not always wrong: a related article can be a fair extra citation."
        ),
        f"- Latency per answer: median {statistics.median(lat):.1f} s, max {max(lat):.1f} s.",
        (
            f"- Cost per answer: {total / len(rows) * 100:.2f} US cents (answers only; grading "
            f"{sum(x['grader_cost_usd'] for x in rows):.2f} USD in total)."
        ),
        "",
        "## Answers that were wrong, refused, or uncited\n",
        "| id | question | answer (start) | why |",
        "|---|---|---|---|",
    ]
    for x in rows:
        bad = (
            x["in_scope"] and (x["refused"] or x["correct"] is False or not x["citation_ok"])
        ) or (not x["in_scope"] and not x["refused"])
        if bad:
            why = x["grader_reason"] or (
                "refused" if x["refused"] else "answered out-of-scope question"
            )
            if x["in_scope"] and not x["citation_ok"] and x["correct"]:
                why = "correct but cites none of the expected articles"
            snippet = x["answer"].replace("\n", " ")[:120]
            lines.append(f"| {x['id']} | {x['question']} | {snippet} | {why} |")
    (out / f"answers_{args.llm}.md").write_text("\n".join(lines) + "\n")
    print((out / f"answers_{args.llm}.md").read_text())


if __name__ == "__main__":
    main()
