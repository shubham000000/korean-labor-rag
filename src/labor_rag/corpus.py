"""Parse law markdown (legalize-kr format) into articles."""

import re
from dataclasses import dataclass
from pathlib import Path

import yaml

LAWS_DIR = Path(__file__).resolve().parents[2] / "data" / "laws"

ARTICLE_RE = re.compile(r"^##### (제\d+조(?:의\d+)?)(?: \((.+)\))?\s*$")
CHAPTER_RE = re.compile(r"^## (?!부칙)(.+?)(?: <[^>]*>)?\s*$")
# <개정 2012.2.1>, <신설 2026.6.9>, <전문개정 ...>: amendment history, not content
NOTE_RE = re.compile(r"\s*<(?:개정|신설|전문개정|본조신설|제목개정|종전)[^>]*>")
DELETED_RE = re.compile(r"^(?:[①-⑳]\s*|\d+\.\s*)?삭제\s*<[^>]*>$")


@dataclass(frozen=True)
class Article:
    law: str  # e.g. 근로기준법
    article: str  # e.g. 제60조, 제43조의2
    title: str  # e.g. 연차 유급휴가
    chapter: str  # e.g. 제4장 근로시간과 휴식
    text: str  # cleaned body
    source_url: str

    @property
    def id(self) -> str:
        return f"{self.law} {self.article}"

    @property
    def header(self) -> str:
        return f"{self.law} {self.article}" + (f" ({self.title})" if self.title else "")


def clean(body: str) -> str:
    lines = []
    for line in body.splitlines():
        line = NOTE_RE.sub("", line).rstrip()
        line = line.replace("\\.", ".")
        line = re.sub(r"\*\*(.)\*\*", r"\1", line)  # **①** -> ①
        if DELETED_RE.match(line.strip()):
            continue
        lines.append(line.strip())
    text = "\n".join(lines)
    return re.sub(r"\n{2,}", "\n", text).strip()


def parse(md: str) -> list[Article]:
    _, front, body = md.split("---", 2)
    meta = yaml.safe_load(front)
    law = meta["제목"]
    source_url = meta.get("출처", "")

    articles: list[Article] = []
    chapter = ""
    current: tuple[str, str] | None = None
    buf: list[str] = []

    def flush() -> None:
        if current:
            text = clean("\n".join(buf))
            if text and not DELETED_RE.match(text):
                articles.append(Article(law, current[0], current[1], chapter, text, source_url))

    for line in body.splitlines():
        if line.startswith("## 부칙"):  # addenda: transitional rules, not used
            break
        if m := ARTICLE_RE.match(line):
            flush()
            current, buf = (m.group(1), m.group(2) or ""), []
        elif (m := CHAPTER_RE.match(line)) and line.startswith("## "):
            flush()
            current, buf = None, []
            chapter = m.group(1)
        elif current:
            buf.append(line)
    flush()
    return articles


def load(laws_dir: Path = LAWS_DIR) -> list[Article]:
    out: list[Article] = []
    for path in sorted(laws_dir.glob("*.md")):
        out.extend(parse(path.read_text(encoding="utf-8")))
    return out
