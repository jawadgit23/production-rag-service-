"""Small shared helpers: retry/timeout wrapper, request-id context, logging."""
from __future__ import annotations

import asyncio
import contextvars
import logging
import random
import re
import time
from typing import Awaitable, Callable, TypeVar

from .errors import ServiceUnavailable

T = TypeVar("T")
request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="-")
logger = logging.getLogger("rag")


class RequestIdFilter(logging.Filter):
    """Attach the current request id to every log record."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_var.get()
        return True


def configure_logging(level: str) -> None:
    """Configure root logging once. Secrets must never be passed to the logger."""
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s [%(request_id)s] %(name)s: %(message)s"))
    handler.addFilter(RequestIdFilter())
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level.upper())


async def call_with_retries(
    func: Callable[[], Awaitable[T]],
    *,
    what: str,
    timeout: float,
    retries: int,
    patience: float = 0.0,
) -> T:
    """Run ``func`` with a per-attempt timeout and exponential backoff.

    Any final failure is converted to :class:`ServiceUnavailable` (HTTP 503) so
    callers never leak provider internals to clients.
    """
    last: Exception | None = None
    attempts = retries + (6 if patience else 0)
    retries = attempts
    for attempt in range(1, attempts + 1):
        try:
            return await asyncio.wait_for(func(), timeout=timeout)
        except FatalProviderError as exc:
            raise ServiceUnavailable(str(exc)) from exc
        except Exception as exc:  # noqa: BLE001 - provider SDKs raise many types
            last = exc
            wait = rate_limit_delay(exc)
            if wait is not None and 0 < wait <= patience:  # patient mode: wait out the quota window
                logger.warning("%s rate-limited; waiting %.0fs as the provider requested", what, wait + 1)
                await asyncio.sleep(wait + 1)
                continue
            logger.warning("%s failed (attempt %d/%d): %s", what, attempt, retries, type(exc).__name__)
            if attempt < retries:
                await asyncio.sleep(min(2 ** attempt, 8) * 0.25 + random.random() * 0.1)
    raise ServiceUnavailable(f"{what} is currently unavailable. Please try again shortly.") from last


class FatalProviderError(Exception):
    """A provider error retrying cannot fix (bad key, unknown model, bad request)."""


class AsyncThrottle:
    """Spaces out calls so at most ``per_minute`` start in any minute (client-side rate limit)."""

    def __init__(self, per_minute: int) -> None:
        self.interval = 60.0 / per_minute if per_minute > 0 else 0.0
        self._next = 0.0
        self._lock = asyncio.Lock()

    async def wait(self) -> None:
        if not self.interval:
            return
        async with self._lock:
            now = time.monotonic()
            delay = self._next - now
            self._next = max(now, self._next) + self.interval
        if delay > 0:
            await asyncio.sleep(delay)


def rate_limit_delay(exc: Exception) -> float | None:
    """Seconds the provider asked us to wait (HTTP 429 / RESOURCE_EXHAUSTED), else None."""
    text = str(exc)
    if "429" not in text and "RESOURCE_EXHAUSTED" not in text:
        return None
    m = re.search(r"retry in ([\d.]+)s", text, re.I) or re.search(r"'retryDelay': '([\d.]+)s'", text)
    if m:
        return float(m.group(1))
    g = re.search(r"try again in (?:(\d+)m)?(?:([\d.]+)s)?", text, re.I)  # Groq: "1m2.5s" / "7.5s"
    if g and (g.group(1) or g.group(2)):
        return int(g.group(1) or 0) * 60 + float(g.group(2) or 0)
    return 30.0
