"""Optional Langfuse tracing (no-op unless both Langfuse keys are configured).

LangGraph node spans come from Langfuse's LangChain callback handler; the raw
Gemini call is additionally recorded as a *generation* with token usage.
"""
from __future__ import annotations

import os
from functools import wraps
from typing import Any, Awaitable, Callable

from .config import Settings
from .utils import logger

_enabled = False


def init_tracing(settings: Settings) -> bool:
    """Enable tracing when keys are present. Keys are passed via the environment
    variables the Langfuse SDK reads; they are never logged."""
    global _enabled
    pk, sk = settings.langfuse_public_key, settings.langfuse_secret_key
    if not (pk and sk):
        _enabled = False
        return False
    os.environ["LANGFUSE_PUBLIC_KEY"] = pk.get_secret_value()
    os.environ["LANGFUSE_SECRET_KEY"] = sk.get_secret_value()
    os.environ["LANGFUSE_HOST"] = settings.langfuse_host
    _enabled = True
    logger.info("Langfuse tracing enabled (host=%s)", settings.langfuse_host)
    return True


def is_enabled() -> bool:
    return _enabled


def graph_config(run_name: str, user_id: str | None = None) -> dict[str, Any]:
    """LangGraph ``config`` with the Langfuse callback attached when enabled."""
    config: dict[str, Any] = {"run_name": run_name}
    if _enabled:
        from langfuse.langchain import CallbackHandler

        config["callbacks"] = [CallbackHandler()]
        config["metadata"] = {"langfuse_user_id": user_id or "anonymous"}
    return config


def traced_generation(name: str) -> Callable:
    """Decorator: record an async LLM call as a Langfuse *generation* when enabled."""

    def deco(fn: Callable[..., Awaitable[Any]]):
        @wraps(fn)
        async def wrapper(*args, **kwargs):
            if not _enabled:
                return await fn(*args, **kwargs)
            from langfuse import observe

            return await observe(name=name, as_type="generation")(fn)(*args, **kwargs)

        return wrapper

    return deco


def update_generation(model: str, prompt_tokens: int, completion_tokens: int) -> None:
    """Attach model + token usage to the current generation (best effort)."""
    if not _enabled:
        return
    try:
        from langfuse import get_client

        get_client().update_current_generation(
            model=model, usage_details={"input": prompt_tokens, "output": completion_tokens}
        )
    except Exception:  # noqa: BLE001 - tracing must never break a request
        logger.debug("Langfuse generation update failed", exc_info=True)


def flush() -> None:
    """Flush buffered traces (call at shutdown or end of an evaluation run)."""
    if not _enabled:
        return
    try:
        from langfuse import get_client

        get_client().flush()
    except Exception:  # noqa: BLE001
        logger.debug("Langfuse flush failed", exc_info=True)
