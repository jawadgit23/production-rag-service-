"""RAGAS evaluation (faithfulness, answer relevancy, context precision/recall).

RAGAS needs an LLM judge and embeddings, so this runs against Gemini
(``PROVIDER=gemini`` + ``GEMINI_API_KEY``) via the LangChain Google wrappers.
"""
from __future__ import annotations

import asyncio
import math
from typing import Any

from app.config import Settings


def _run_coro(coro):
    """Run a coroutine from sync code, even when an event loop is already running here."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(1) as pool:  # separate thread => separate event loop
        return pool.submit(asyncio.run, coro).result()


class ProviderEmbeddings:
    """LangChain ``Embeddings`` adapter over our own embedding provider (used by RAGAS).

    Provides native async methods (RAGAS calls these inside its event loop) and
    loop-safe sync fallbacks.
    """

    def __new__(cls, *args, **kwargs):  # build the subclass lazily so langchain stays an optional import
        from langchain_core.embeddings import Embeddings

        class _Impl(Embeddings):
            def __init__(self, provider) -> None:
                self._p = provider

            def embed_documents(self, texts: list[str]) -> list[list[float]]:
                return _run_coro(self._p.embed_documents(texts))

            def embed_query(self, text: str) -> list[float]:
                return _run_coro(self._p.embed_query(text))

            async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
                return await self._p.embed_documents(texts)

            async def aembed_query(self, text: str) -> list[float]:
                return await self._p.embed_query(text)

        return _Impl(*args, **kwargs)


def build_ragas_models(settings: Settings):
    """LangChain-wrapped judge chat model + embeddings for RAGAS (Groq or Gemini)."""
    from langchain_core.rate_limiters import InMemoryRateLimiter
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper

    from app.ingestion.embeddings import build_embedder

    rpm = settings.llm_requests_per_minute
    limiter = InMemoryRateLimiter(requests_per_second=rpm / 60) if rpm else None  # respect the quota
    kind = settings.effective_llm_provider
    if kind == "groq" and settings.groq_api_key is not None:
        from langchain_groq import ChatGroq

        chat = ChatGroq(model=settings.groq_judge_model or settings.groq_llm_model, temperature=0,
                        api_key=settings.groq_api_key.get_secret_value(), rate_limiter=limiter)
    elif kind == "gemini" and settings.gemini_api_key is not None:
        from langchain_google_genai import ChatGoogleGenerativeAI

        chat = ChatGoogleGenerativeAI(model=settings.ragas_judge_model, temperature=0, rate_limiter=limiter,
                                      google_api_key=settings.gemini_api_key.get_secret_value())
    else:
        raise RuntimeError("RAGAS needs a real LLM judge: set PROVIDER=groq (GROQ_API_KEY) or PROVIDER=gemini (GEMINI_API_KEY).")
    return LangchainLLMWrapper(chat), LangchainEmbeddingsWrapper(ProviderEmbeddings(build_embedder(settings)))


def run_ragas(samples: list[dict[str, Any]], llm, embeddings, timeout: int = 180,
              strictness: int = 3, max_workers: int = 2) -> dict[str, Any]:
    """Evaluate samples ``{question, answer, contexts, reference}``; returns means + per-question scores.

    ``strictness`` is how many questions answer-relevancy generates per answer (RAGAS default 3).
    Groq only supports one completion per call, so use 1 there.

    NaN scores (judge failures) are excluded from the means and counted.
    """
    from ragas import EvaluationDataset, SingleTurnSample, evaluate
    from ragas.metrics import Faithfulness, LLMContextPrecisionWithReference, LLMContextRecall, ResponseRelevancy
    from ragas.run_config import RunConfig

    dataset = EvaluationDataset(samples=[
        SingleTurnSample(user_input=s["question"], response=s["answer"], retrieved_contexts=s["contexts"], reference=s["reference"])
        for s in samples
    ])
    result = evaluate(
        dataset, metrics=[Faithfulness(), ResponseRelevancy(strictness=strictness), LLMContextPrecisionWithReference(), LLMContextRecall()],
        llm=llm, embeddings=embeddings, run_config=RunConfig(timeout=timeout, max_retries=5, max_workers=max_workers), raise_exceptions=False,
        show_progress=False,
    )
    df = result.to_pandas()
    metric_cols = [c for c in df.columns if c not in ("user_input", "response", "retrieved_contexts", "reference")]
    means, failures = {}, {}
    for c in metric_cols:
        vals = [float(v) for v in df[c] if v is not None and not math.isnan(float(v))]
        means[c] = round(sum(vals) / len(vals), 4) if vals else None
        failures[c] = len(df) - len(vals)
    per_q = [{"id": s["id"], **{c: (None if math.isnan(float(df.iloc[i][c])) else round(float(df.iloc[i][c]), 4)) for c in metric_cols}}
             for i, s in enumerate(samples)]
    return {"samples": len(samples), "means": means, "nan_counts": failures, "per_question": per_q}
