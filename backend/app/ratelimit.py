"""In-memory sliding-window rate limiter and request metrics.

Single-process only; swap for Redis when running several workers.
"""
from __future__ import annotations

import time
from collections import defaultdict, deque
from dataclasses import dataclass, field

from .errors import TooManyRequests


class RateLimiter:
    def __init__(self, max_requests: int, window_seconds: int) -> None:
        self.max, self.window = max_requests, window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def check(self, key: str) -> None:
        """Record a hit for ``key`` or raise 429 with a Retry-After header."""
        now = time.monotonic()
        q = self._hits[key]
        while q and now - q[0] > self.window:
            q.popleft()
        if len(q) >= self.max:
            retry = max(1, int(self.window - (now - q[0])))
            raise TooManyRequests("Rate limit exceeded. Slow down.", headers={"Retry-After": str(retry)})
        q.append(now)


@dataclass
class Metrics:
    """Latency / error / token counters for the /api/metrics report."""

    latencies_ms: deque[float] = field(default_factory=lambda: deque(maxlen=5000))
    requests: int = 0
    errors: int = 0
    questions: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    ask_latencies_ms: deque[float] = field(default_factory=lambda: deque(maxlen=5000))

    def record_request(self, latency_ms: float, status: int) -> None:
        self.requests += 1
        self.latencies_ms.append(latency_ms)
        if status >= 500:
            self.errors += 1

    def record_question(self, latency_ms: float, prompt_tokens: int, completion_tokens: int) -> None:
        self.questions += 1
        self.ask_latencies_ms.append(latency_ms)
        self.prompt_tokens += prompt_tokens
        self.completion_tokens += completion_tokens

    @staticmethod
    def _pct(values: deque[float], p: float) -> float:
        if not values:
            return 0.0
        s = sorted(values)
        return round(s[min(len(s) - 1, int(p / 100 * len(s)))], 1)

    def snapshot(self, in_price: float, out_price: float) -> dict:
        cost = (self.prompt_tokens * in_price + self.completion_tokens * out_price) / 1_000_000
        return {
            "requests": self.requests,
            "error_rate": round(self.errors / self.requests, 4) if self.requests else 0.0,
            "latency_ms": {"p50": self._pct(self.latencies_ms, 50), "p95": self._pct(self.latencies_ms, 95)},
            "questions": self.questions,
            "question_latency_ms": {"p50": self._pct(self.ask_latencies_ms, 50), "p95": self._pct(self.ask_latencies_ms, 95)},
            "tokens": {"prompt": self.prompt_tokens, "completion": self.completion_tokens},
            "estimated_cost_usd": round(cost, 6),
            "cost_per_question_usd": round(cost / self.questions, 6) if self.questions else 0.0,
        }
