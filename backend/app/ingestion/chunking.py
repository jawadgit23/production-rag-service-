"""Structure-aware recursive chunking (section -> paragraph -> sentence -> words)."""
from __future__ import annotations

import re
from dataclasses import dataclass

from .extraction import Section

_TOKEN = re.compile(r"\w+|[^\w\s]", re.UNICODE)
_SENTENCE = re.compile(r"(?<=[.!?؟۔])\s+")


def count_tokens(text: str) -> int:
    """Approximate token count (words + punctuation).

    A real tokenizer would need a network download; this estimate is within a
    modest margin of subword tokenizers and is used consistently for all
    configurations so comparisons stay fair.
    """
    return len(_TOKEN.findall(text))


_MARK_WORDS = r"(?:Week|Day|Step|Chapter|Lesson|Module|Unit|Phase|Session|Sprint|Stage|Level)"
_MARKER_SPLIT = re.compile(rf"(?=\b{_MARK_WORDS}\s+\d+\b)")
_MARKER_START = re.compile(rf"{_MARK_WORDS}\s+\d+\b")


def split_marked_items(text: str, min_tokens: int = 12) -> list[str]:
    """Split roadmap/syllabus-style text ("Week 1 ... Week 2 ...") into one item per marker.

    Only applies when at least two capitalised markers are present; tiny items are merged
    into the next one. Otherwise the text is returned unchanged.
    """
    parts = [p.strip() for p in _MARKER_SPLIT.split(text) if p.strip()]
    if sum(bool(_MARKER_START.match(p)) for p in parts) < 2:
        return [text]
    merged: list[str] = []
    carry = ""
    for part in parts:
        part = f"{carry} {part}".strip() if carry else part
        if count_tokens(part) < min_tokens:
            carry = part
            continue
        merged.append(part)
        carry = ""
    if carry:
        merged.append(carry) if not merged else merged.__setitem__(-1, f"{merged[-1]} {carry}")
    return merged


@dataclass
class Chunk:
    index: int
    text: str
    page: int | None
    section: str | None
    token_count: int

    @property
    def embedding_text(self) -> str:
        """Text sent to the embedder: the section title adds useful context."""
        return f"{self.section}\n{self.text}" if self.section else self.text


def _split_units(text: str, size: int) -> list[str]:
    """Break text into units no larger than ``size`` tokens."""
    units: list[str] = []
    for para in (p.strip() for p in text.split("\n\n")):
        if not para:
            continue
        if count_tokens(para) <= size:
            units.append(para)
            continue
        for sent in _SENTENCE.split(para):
            sent = sent.strip()
            if not sent:
                continue
            if count_tokens(sent) <= size:
                units.append(sent)
            else:  # pathological: hard-wrap on words
                words, cur = sent.split(), []
                for w in words:
                    cur.append(w)
                    if count_tokens(" ".join(cur)) >= size:
                        units.append(" ".join(cur))
                        cur = []
                if cur:
                    units.append(" ".join(cur))
    return units


def chunk_section(section: Section, size: int, overlap: int) -> list[tuple[str, int]]:
    """Pack units of one section into chunks with overlap. Returns (text, tokens)."""
    units = _split_units(section.text, size)
    chunks: list[tuple[str, int]] = []
    cur: list[str] = []
    cur_tokens = 0
    fresh = False  # True when cur holds content not yet emitted (beyond overlap)
    for unit in units:
        t = count_tokens(unit)
        if cur and cur_tokens + t > size:
            chunks.append(("\n\n".join(cur), cur_tokens))
            tail: list[str] = []
            tail_tokens = 0
            for u in reversed(cur):  # carry trailing units as overlap
                ut = count_tokens(u)
                if tail_tokens + ut > overlap:
                    break
                tail.insert(0, u)
                tail_tokens += ut
            if tail_tokens + t > size:  # overlap would overflow: drop it
                tail, tail_tokens = [], 0
            cur, cur_tokens = tail, tail_tokens
        cur.append(unit)
        cur_tokens += t
        fresh = True
    if cur and fresh:
        chunks.append(("\n\n".join(cur), cur_tokens))
    return chunks


def chunk_sections(sections: list[Section], size: int, overlap: int) -> list[Chunk]:
    """Chunk every section; sections are hard boundaries (never merged)."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than chunk size")
    out: list[Chunk] = []
    for sec in sections:
        items = split_marked_items(sec.text)  # roadmap-style lists: one chunk per item
        for item in items:
            piece = sec if len(items) == 1 else Section(item, sec.page, sec.section)
            for text, tokens in chunk_section(piece, size, overlap):
                out.append(Chunk(len(out), text, sec.page, sec.section, tokens))
    return out
