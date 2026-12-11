"""Write a cited answer from retrieved chunks with Claude.

Each chunk is sent as a document with citations enabled, so every cited sentence points
at a document index, and from there at exact articles. No parsing of [제60조]-style text.
"""

import time
from dataclasses import dataclass, field

import anthropic

from labor_rag.store import Hit

MODEL = "claude-opus-5-5"
PRICE_PER_MTOK = {"input": 4.00, "output": 20.00}  # claude-opus-5-5, USD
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

    @property
    def cost_usd(self) -> float:
        return (
            self.input_tokens * PRICE_PER_MTOK["input"]
            + self.output_tokens * PRICE_PER_MTOK["output"]
        ) / 1e6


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


def answer(question: str, hits: list[Hit], client: anthropic.Anthropic | None = None) -> Answer:
    client = client or anthropic.Anthropic()
    t0 = time.time()
    response = client.beta.messages.create(
        model=MODEL,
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

    return Answer(
        text=text.strip(),
        cited_articles=cited,
        refused=text.strip().startswith(NOT_COVERED) or response.stop_reason == "refusal",
        stop_reason=response.stop_reason,
        input_tokens=response.usage.input_tokens,
        output_tokens=response.usage.output_tokens,
        latency_s=latency,
        citations=citations,
    )
