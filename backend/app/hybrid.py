"""Keyword (BM25) scoring and rank fusion for hybrid retrieval.

Dense embeddings match *meaning* but blur exact tokens such as "Week 1" vs "Week 11"
or rare terms like "ReAct". BM25 matches the exact words. The two rankings are merged
with Reciprocal Rank Fusion (RRF).
"""
from __future__ import annotations

import math
import re
from collections import Counter

from .ingestion.embeddings import _STOP

QUERY_STOP = _STOP | frozenset("me tell only please give show explain describe list about summarize summary detail details".split())
_WORD = re.compile(r"\w+", re.UNICODE)


def _norm(tok: str) -> str:
    """Lower-case and strip a plural 's' so "weeks" matches "week"."""
    tok = tok.lower()
    return tok[:-1] if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss") else tok


def tokenize(text: str) -> list[str]:
    """Content words only (stop words removed), digits kept."""
    return [t for t in (_norm(w) for w in _WORD.findall(text)) if t not in QUERY_STOP]


class BM25:
    """Okapi BM25 over a small in-memory set of documents (token lists)."""

    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.tf = [Counter(d) for d in docs]
        self.lengths = [len(d) for d in docs]
        self.n = len(docs)
        self.avg = (sum(self.lengths) / self.n) if self.n else 1.0
        self.df: Counter[str] = Counter()
        for d in docs:
            self.df.update(set(d))

    def idf(self, term: str) -> float:
        df = self.df.get(term, 0)
        return math.log(1 + (self.n - df + 0.5) / (df + 0.5))

    def scores(self, query_terms: list[str]) -> list[float]:
        out = []
        for tf, length in zip(self.tf, self.lengths):
            s = 0.0
            for t in set(query_terms):
                f = tf.get(t, 0)
                if f:
                    s += self.idf(t) * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * length / (self.avg or 1.0)))
            out.append(s)
        return out


def coverage(query_terms: list[str], doc_terms: list[str]) -> tuple[float, int, bool]:
    """(share of distinct query terms in the doc, matched count, all numbers in the query present).

    The number check keeps "week 11" from matching a "Week 1" passage on the word "week" alone.
    """
    q = set(query_terms)
    if not q:
        return 0.0, 0, False
    d = set(doc_terms)
    numbers_ok = all(t in d for t in q if t.isdigit())
    return len(q & d) / len(q), len(q & d), numbers_ok


def rrf(rankings: list[list[str]], k: int = 60) -> dict[str, float]:
    """Reciprocal Rank Fusion: score(id) = sum over rankings of 1 / (k + rank)."""
    fused: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            fused[item] = fused.get(item, 0.0) + 1.0 / (k + rank)
    return fused
