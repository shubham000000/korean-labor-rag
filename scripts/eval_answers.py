"""Answer eval: Claude answers all 40 questions from the best retrieval setup, then a
Claude grader compares each answer with the expected answer.

    python scripts/eval_answers.py            # article chunks + hybrid retrieval, bge-m3
    python scripts/eval_answers.py --limit 3  # quick smoke test

Costs real money (roughly US$1-3 for all 40 with claude-opus-5-5). Writes
eval/results/answers.md and eval/results/answers.jsonl.
"""

import argparse
import json
import statistics
from pathlib import Path

import anthropic
import numpy as np

from labor_rag import db, embeddings
from labor_rag.answer import MODEL, answer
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


def grade(client, q: dict, text: str) -> dict:
    r = client.messages.create(
        model=MODEL,
        max_tokens=2000,
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": GRADE_SCHEMA}},
        messages=[
            {
                "role": "user",
                "content": GRADER.format(
                    question=q["question"], reference=q["answer"], answer=text
                ),
            }
        ],
    )
    data = json.loads(next(b.text for b in r.content if b.type == "text"))
    data["cost_usd"] = (r.usage.input_tokens * 4 + r.usage.output_tokens * 20) / 1e6
    return data


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=list(embeddings.MODELS), default="bge-m3")
    p.add_argument("--method", default="article")
    p.add_argument("--limit", type=int, default=0)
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

    client = anthropic.Anthropic()
    rows = []
    with db.connect() as conn:
        r = Retriever(conn, args.method, args.model)
        for q in questions:
            hits = r.hybrid(q["question"], vec_of[q["question"]], K)
            a = answer(q["question"], hits, client)
            in_scope = bool(q["sources"])
            g = grade(client, q, a.text) if in_scope and not a.refused else None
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
    with (out / "answers.jsonl").open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    ins = [x for x in rows if x["in_scope"]]
    oos = [x for x in rows if not x["in_scope"]]

    def pct(xs, key):
        return f"{sum(bool(x[key]) for x in xs) / len(xs):.0%}" if xs else "-"

    lat = [x["latency_s"] for x in rows]
    lines = [
        f"# Answer eval: {MODEL}, {args.method} chunks + hybrid retrieval ({args.model})\n",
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
    (out / "answers.md").write_text("\n".join(lines) + "\n")
    print((out / "answers.md").read_text())


if __name__ == "__main__":
    main()
