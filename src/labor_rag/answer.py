"""Write a cited answer from retrieved chunks.

Two answer models:
- gemini (default, free tier): documents are numbered [1]..[k]; Gemini returns JSON with the
  answer and the numbers of the documents it used.
- claude: each chunk is sent as a document with citations enabled, so every cited sentence
  points at a document index. Needs an Anthropic API key with credit.
Either way, citations map to document indexes, and from there to exact articles.
"""

import time
from dataclasses import dataclass, field

from labor_rag import gemini
from labor_rag.store import Hit

CLAUDE_MODEL = "claude-opus-5-5"
CLAUDE_PRICE_PER_MTOK = {"input": 4.00, "output": 20.00}  # USD
NOT_COVERED = "NOT_COVERED"

SYSTEM = f"""You answer questions about Korean employment law for workers in Korea.

Use only the provided documents. Each document is an article (or part of one) of 근로기준법,
근로자퇴직급여 보장법, or their 시행령.

- Answer in the language of the question: Korean questions in Korean, English questions in English.
- Be brief: 2 to 5 sentences, plain language a worker understands. Give the concrete numbers
  (days, percentages, deadlines) and the main exception, if any.
- Support every factual statement with the documents. Do not add facts from general knowledge.
- If the documents do not answer the question, reply with exactly one short paragraph that starts
  with "{NOT_COVERED}:" and says which topic is missing, and do not answer from memory.
"""


@dataclass
class Answer:
    text: str
    cited_articles: list[str]
    refused: bool
    stop_reason: str
    input_tokens: int
    output_tokens: int
    latency_s: float
    citations: list[dict] = field(default_factory=list)
    cost_usd: float = 0.0  # 0 on Gemini's free tier
    model: str = ""  # the model that actually answered (Gemini may fall back to another)


def _documents(hits: list[Hit]) -> list[dict]:
    return [
        {
            "type": "document",
            "source": {"type": "text", "media_type": "text/plain", "data": h.content},
            "title": ", ".join(h.article_ids),
            "citations": {"enabled": True},
        }
        for h in hits
    ]


def answer_claude(question: str, hits: list[Hit], client=None) -> Answer:
    import anthropic

    client = client or anthropic.Anthropic()
    t0 = time.time()
    response = client.beta.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=16000,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",  # if a safety classifier declines, the API retries on a fallback model
        output_config={"effort": "medium"},
        system=SYSTEM,
        messages=[
            {"role": "user", "content": [*_documents(hits), {"type": "text", "text": question}]}
        ],
    )
    latency = time.time() - t0

    text, cited, citations = "", [], []
    for block in response.content:
        if block.type != "text":
            continue
        text += block.text
        for c in getattr(block, "citations", None) or []:
            idx = getattr(c, "document_index", None)
            if idx is None or idx >= len(hits):
                continue
            citations.append({"document": idx, "cited_text": c.cited_text})
            cited.extend(a for a in hits[idx].article_ids if a not in cited)

    u = response.usage
    return Answer(
        text=text.strip(),
        cited_articles=cited,
        refused=text.strip().startswith(NOT_COVERED) or response.stop_reason == "refusal",
        stop_reason=response.stop_reason,
        input_tokens=u.input_tokens,
        output_tokens=u.output_tokens,
        latency_s=latency,
        citations=citations,
        model=response.model,
        cost_usd=(
            u.input_tokens * CLAUDE_PRICE_PER_MTOK["input"]
            + u.output_tokens * CLAUDE_PRICE_PER_MTOK["output"]
        )
        / 1e6,
    )


GEMINI_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "not_covered": {
            "type": "BOOLEAN",
            "description": "true if the documents do not answer the question",
        },
        "answer": {
            "type": "STRING",
            "description": "the answer, with [n] after each statement naming its document(s)",
        },
        "cited_documents": {
            "type": "ARRAY",
            "items": {"type": "INTEGER"},
            "description": "numbers of the documents the answer relies on",
        },
    },
    "required": ["not_covered", "answer", "cited_documents"],
}


def answer_gemini(
    question: str, hits: list[Hit], client=None, budget_s: float | None = None
) -> Answer:
    docs = "\n\n".join(
        f"[{i}] {', '.join(h.article_ids)}\n{h.content}" for i, h in enumerate(hits, 1)
    )
    prompt = (
        f"Documents:\n\n{docs}\n\nQuestion: {question}\n\n"
        "Write [n] after each statement, n being the number of the document that supports it. "
        f'If the documents do not answer the question, set not_covered to true and start the answer with "{NOT_COVERED}:".'
    )
    t0 = time.time()
    data, usage = gemini.generate_json(prompt, GEMINI_SCHEMA, system=SYSTEM, budget_s=budget_s)
    latency = time.time() - t0
    text = data["answer"].strip()
    cited: list[str] = []
    nums = sorted({n for n in data.get("cited_documents", []) if 1 <= n <= len(hits)})
    for n in nums:
        cited.extend(a for a in hits[n - 1].article_ids if a not in cited)
    refused = bool(data.get("not_covered")) or text.startswith(NOT_COVERED)
    return Answer(
        text=text,
        cited_articles=[] if refused else cited,
        refused=refused,
        stop_reason="stop",
        input_tokens=usage.get("promptTokenCount", 0),
        output_tokens=usage.get("candidatesTokenCount", 0) + usage.get("thoughtsTokenCount", 0),
        latency_s=latency,
        citations=[{"document": n - 1} for n in nums],
        model=usage.get("model", gemini.MODEL),
    )


ANSWERERS = {"gemini": answer_gemini, "claude": answer_claude}
LLM_NAMES = {"gemini": gemini.MODEL, "claude": CLAUDE_MODEL}
