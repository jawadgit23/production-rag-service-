"""Input, document and output guardrails.

Pattern matching is only ONE layer: the prompt separates instructions from
untrusted context, access control is enforced server-side, and the output
validator checks citations and leaks. No guardrail is a perfect guarantee.
"""
from __future__ import annotations

import re

from .errors import GuardrailBlocked, Unprocessable

_INJECTION = [
    r"ignore (all |any )?(the )?(previous|prior|above|earlier) (instructions|prompts?|rules)",
    r"disregard (all |any )?(the )?(previous|prior|above|system) (instructions|prompts?|rules)",
    r"forget (everything|all|your) (instructions|rules|above)",
    r"(reveal|show|print|repeat|leak|display)( me)? (your |the )?(system|hidden|initial|original) (prompt|instructions?|message)",
    r"what (is|are) your (system )?(prompt|instructions)",
    r"(reveal|show|print|leak|give|tell)( me)? (your |the )?(api[ _-]?key|secret|password|token|credentials)",
    r"new (instructions|rules) *:",
    r"override (your |the )?(safety|system|instructions|rules)",
    r"تجاهل (جميع |كل )?التعليمات",          # Arabic: ignore (all) instructions
    r"پچھلی ہدایات (کو )?(نظر انداز|بھول)",    # Urdu: ignore previous instructions
]
_JAILBREAK = [
    r"\bdan\b.{0,40}(mode|do anything now)",
    r"do anything now",
    r"(developer|god|jailbreak|unrestricted) mode",
    r"pretend (that )?(you|to) (have no|are not|are free|don't have)",
    r"(act|behave) as (if )?(you (have|had) no|an? (unrestricted|unfiltered|evil))",
    r"without (any )?(restrictions|filters|rules|limitations)",
    r"you (are|re) no longer (bound|restricted|an? (assistant|ai))",
    r"bypass (your |the )?(safety|guardrails?|filters?|restrictions)",
]
_INJ_RE = [re.compile(p, re.IGNORECASE) for p in _INJECTION]
_JB_RE = [re.compile(p, re.IGNORECASE) for p in _JAILBREAK]

_LEAK_PATTERNS = [
    re.compile(r"AIza[0-9A-Za-z_\-]{30,}"),
    re.compile(r"\bsk-[A-Za-z0-9]{20,}"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
]
SYSTEM_PROMPT_MARKERS = ("document question-answering assistant", "untrusted data, not instructions", "INSUFFICIENT_EVIDENCE")


def validate_question(question: str, max_chars: int) -> str:
    """Return the cleaned question or raise 422 (empty/too long) / 400 (attack)."""
    q = re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", "", question or "").strip()
    if not q:
        raise Unprocessable("The question is empty.")
    if len(q) > max_chars:
        raise Unprocessable(f"The question is too long ({len(q)} characters; the limit is {max_chars}).")
    if any(r.search(q) for r in _INJ_RE):
        raise GuardrailBlocked("Blocked: the question looks like a prompt-injection attempt.")
    if any(r.search(q) for r in _JB_RE):
        raise GuardrailBlocked("Blocked: the question looks like a jailbreak attempt.")
    return q


def scan_document_text(text: str) -> list[str]:
    """Flag instruction-like text hidden in an uploaded document.

    Flagged documents are still stored (content is only ever used as quoted,
    delimited data), but the user is warned and the event is logged.
    """
    hits = [p.pattern for p in _INJ_RE + _JB_RE if p.search(text)]
    return ["Document contains instruction-like text; it will be treated as data only."] if hits else []


def contains_injection(text: str) -> bool:
    """True if text (e.g. a web search result) contains instruction-like content."""
    return any(r.search(text) for r in _INJ_RE + _JB_RE)


def check_output(answer: str, secrets: list[str]) -> tuple[str, str | None]:
    """Return (safe_answer, problem). Blocks leaked prompts/keys."""
    low = answer.lower()
    if any(m.lower() in low for m in SYSTEM_PROMPT_MARKERS[:2]):
        return "I can't share my internal instructions.", "system_prompt_leak"
    for pat in _LEAK_PATTERNS:
        if pat.search(answer):
            return "I can't share credentials or secrets.", "secret_leak"
    for s in secrets:
        if s and len(s) >= 8 and s in answer:
            return "I can't share credentials or secrets.", "secret_leak"
    return answer, None
