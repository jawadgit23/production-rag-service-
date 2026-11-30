"""Retrieval and answer metrics (pure functions, unit-tested)."""
from __future__ import annotations

import re
from collections import Counter


def norm(text: str) -> str:
    """Lower-case and collapse whitespace for substring matching."""
    return re.sub(r"\s+", " ", text.lower()).strip()


def covered_phrases(chunk_text: str, evidence: list[str]) -> set[str]:
    """Evidence phrases contained in a chunk."""
    t = norm(chunk_text)
    return {e for e in evidence if norm(e) in t}


def hit_at_k(chunks: list[str], evidence: list[str], k: int) -> float:
    """1.0 if any evidence phrase appears in the top-k chunks."""
    return float(any(covered_phrases(c, evidence) for c in chunks[:k]))


def recall_at_k(chunks: list[str], evidence: list[str], k: int) -> float:
    """Fraction of evidence phrases found within the top-k chunks."""
    found: set[str] = set()
    for c in chunks[:k]:
        found |= covered_phrases(c, evidence)
    return len(found) / len(evidence) if evidence else 0.0


def reciprocal_rank(chunks: list[str], evidence: list[str]) -> float:
    """1/rank of the first chunk containing any evidence phrase (0 if none)."""
    for i, c in enumerate(chunks, start=1):
        if covered_phrases(c, evidence):
            return 1.0 / i
    return 0.0


def token_f1(pred: str, ref: str) -> float:
    """Bag-of-words F1 between an answer and the reference answer."""
    p, r = re.findall(r"\w+", pred.lower()), re.findall(r"\w+", ref.lower())
    common = sum((Counter(p) & Counter(r)).values())
    if not common:
        return 0.0
    prec, rec = common / len(p), common / len(r)
    return 2 * prec * rec / (prec + rec)


def faithfulness_proxy(answer: str, context: str) -> float:
    """Lexical groundedness: share of answer content words found in the cited context.

    A cheap, deterministic proxy; an LLM judge or RAGAS gives a stronger signal.
    """
    stop = {"the", "a", "an", "of", "to", "in", "and", "is", "are", "it", "that", "for", "on", "with", "as", "by"}
    words = [w for w in re.findall(r"\w+", re.sub(r"\[S\d+\]", "", answer).lower()) if w not in stop]
    if not words:
        return 0.0
    ctx = set(re.findall(r"\w+", context.lower()))
    return sum(w in ctx for w in words) / len(words)


def mean(values: list[float]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0
