"""Keyword search: Kiwi morphemes + character bigrams, ranked with BM25.

Why not Postgres full-text: it has no Korean tokenizer, and ts_rank ignores how rare a word
is (no IDF), so common words like 근로자 would dominate. The corpus is a few hundred chunks,
so BM25 in memory is instant.
"""

import math
import re
from collections import Counter
from functools import lru_cache

KEEP_TAGS = {"NNG", "NNP", "XR", "SL"}  # nouns, roots, latin words


@lru_cache
def _kiwi():
    from kiwipiepy import Kiwi

    return Kiwi()


def tokenize(text: str) -> list[str]:
    """Nouns, plus their 2-character pieces so 퇴직금 also matches 퇴직(급여)."""
    out: list[str] = []
    for t in _kiwi().tokenize(text):
        if t.tag not in KEEP_TAGS:
            continue
        word = t.form.lower()
        if t.tag == "SL":
            if len(word) > 2:
                out.append(word)
            continue
        if len(word) >= 2:
            out.append(word)
        if len(word) >= 3 and re.fullmatch(r"[가-힣]+", word):
            out.extend(word[i : i + 2] for i in range(len(word) - 1))
    return out


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(d) for d in docs]
        self.len = [len(d) for d in docs]
        self.avg = sum(self.len) / max(len(docs), 1)
        df = Counter(w for d in docs for w in set(d))
        n = len(docs)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}

    def scores(self, query: list[str]) -> list[float]:
        out = []
        for tf, n in zip(self.tf, self.len, strict=True):
            s = 0.0
            for w in set(query):
                if f := tf.get(w):
                    s += (
                        self.idf[w]
                        * f
                        * (self.k1 + 1)
                        / (f + self.k1 * (1 - self.b + self.b * n / self.avg))
                    )
            out.append(s)
        return out

    def top(self, query: list[str], k: int) -> list[int]:
        s = self.scores(query)
        return [i for i in sorted(range(len(s)), key=lambda i: -s[i])[:k] if s[i] > 0]
