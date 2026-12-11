"""Two chunking methods to compare in the eval.

- fixed:   the classic baseline. Each law is one long text cut every N characters,
           ignoring article boundaries. Citations come from which articles a chunk overlaps.
- article: Korean-law-aware. One chunk per article (조), split at paragraph markers (①②…)
           when long, and every chunk starts with its law and article name.
"""

import re
from dataclasses import dataclass

from labor_rag.corpus import Article

PARAGRAPH_RE = re.compile(r"^[①-⑳]")


@dataclass(frozen=True)
class Chunk:
    method: str
    text: str
    article_ids: tuple[str, ...]  # what a correct citation of this chunk looks like


def fixed_size(text: str, size: int = 500, overlap: int = 50) -> list[str]:
    if size <= overlap:
        raise ValueError("size must be larger than overlap")
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start : start + size])
        start += size - overlap
    return chunks


def fixed_chunks(articles: list[Article], size: int = 500, overlap: int = 50) -> list[Chunk]:
    out: list[Chunk] = []
    for law in dict.fromkeys(a.law for a in articles):
        spans: list[tuple[int, int, str]] = []
        parts: list[str] = []
        pos = 0
        for a in (a for a in articles if a.law == law):
            block = (
                f"{a.article} ({a.title})\n{a.text}\n" if a.title else f"{a.article}\n{a.text}\n"
            )
            spans.append((pos, pos + len(block), a.id))
            parts.append(block)
            pos += len(block)
        doc = "".join(parts)
        start = 0
        while start < len(doc):
            end = min(start + size, len(doc))
            ids = tuple(i for s, e, i in spans if s < end and e > start)
            out.append(Chunk("fixed", f"{law}\n{doc[start:end]}", ids))
            if end == len(doc):
                break
            start = end - overlap
    return out


def article_chunks(articles: list[Article], max_chars: int = 800) -> list[Chunk]:
    out: list[Chunk] = []
    for a in articles:
        header = a.header
        if len(a.text) <= max_chars:
            out.append(Chunk("article", f"{header}\n{a.text}", (a.id,)))
            continue
        # split into paragraphs (① … ⑳); numbered items stay with their paragraph when they fit
        paragraphs: list[str] = []
        for line in a.text.splitlines():
            if PARAGRAPH_RE.match(line) or not paragraphs:
                paragraphs.append(line)
            else:
                paragraphs[-1] += "\n" + line
        # a paragraph that is itself too long is split at its numbered items (1. 2. …)
        units = [u for p in paragraphs for u in (p.split("\n") if len(p) > max_chars else [p])]
        buf = ""
        for p in units:
            if buf and len(buf) + len(p) + 1 > max_chars:
                out.append(Chunk("article", f"{header}\n{buf}", (a.id,)))
                buf = p
            else:
                buf = f"{buf}\n{p}" if buf else p
        if buf:
            out.append(Chunk("article", f"{header}\n{buf}", (a.id,)))
    return out


METHODS = {"fixed": fixed_chunks, "article": article_chunks}
