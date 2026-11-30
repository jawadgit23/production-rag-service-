"""Embedding providers behind one interface (swap without touching callers)."""
from __future__ import annotations

import asyncio
import hashlib
import math
import re
from typing import Protocol

from ..config import Settings
from ..utils import call_with_retries


class EmbeddingProvider(Protocol):
    """Interface every embedding backend implements."""

    name: str
    dimensions: int

    async def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    async def embed_query(self, text: str) -> list[float]: ...


def _normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


class GeminiEmbeddings:
    """Gemini embeddings via the google-genai SDK (async, batched, retried)."""

    name = "gemini"

    def __init__(self, settings: Settings) -> None:
        from google import genai
        from google.genai import types

        if settings.gemini_api_key is None:
            raise RuntimeError("GEMINI_API_KEY is not set (or use PROVIDER=local).")
        self._types = types
        self._client = genai.Client(api_key=settings.gemini_api_key.get_secret_value())
        self._model = settings.gemini_embedding_model
        self.dimensions = settings.embedding_dimensions
        self._timeout = settings.external_timeout_seconds
        self._retries = settings.external_max_retries
        self._patience = settings.rate_limit_patience_seconds
        self._batch = settings.embedding_batch_size
        self._sem = asyncio.Semaphore(settings.embedding_concurrency)

    async def _embed(self, texts: list[str], task: str) -> list[list[float]]:
        async def call() -> list[list[float]]:
            resp = await self._client.aio.models.embed_content(
                model=self._model,
                contents=texts,
                config=self._types.EmbedContentConfig(task_type=task, output_dimensionality=self.dimensions),
            )
            return [_normalize(list(e.values)) for e in resp.embeddings]

        async with self._sem:
            return await call_with_retries(call, what="Embedding service", timeout=self._timeout, retries=self._retries,
                                            patience=self._patience)

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        batches = [texts[i : i + self._batch] for i in range(0, len(texts), self._batch)]
        results = await asyncio.gather(*(self._embed(b, "RETRIEVAL_DOCUMENT") for b in batches))
        return [v for batch in results for v in batch]

    async def embed_query(self, text: str) -> list[float]:
        return (await self._embed([text], "RETRIEVAL_QUERY"))[0]


_STOP = frozenset(
    "a an the of to in on for and or is are was were be been being what which who whom how why when where does do did "
    "can could should would will with by as at from that this these those it its into than then there their they i you "
    "we my your our about if so such not no".split()
)
_WORD = re.compile(r"\w+", re.UNICODE)


class LocalHashEmbeddings:
    """Deterministic offline embedder (hashed bag of words + bigrams).

    NOT a semantic model: it only matches shared vocabulary. It exists so the
    whole pipeline, tests and evaluation harness run without network access or
    API keys. Production use should select ``PROVIDER=gemini``.
    """

    name = "local-hash"
    dimensions = 384

    def _vec(self, text: str) -> list[float]:
        vec = [0.0] * self.dimensions
        words = [w.lower() for w in _WORD.findall(text)]
        words = [w for w in words if w not in _STOP]
        feats = [(w, 1.0) for w in words] + [(f"{a}_{b}", 0.7) for a, b in zip(words, words[1:])]
        for feat, weight in feats:
            h = int.from_bytes(hashlib.blake2b(feat.encode(), digest_size=8).digest(), "big")
            vec[h % self.dimensions] += weight  # non-negative: cosine reflects shared vocabulary
        return _normalize(vec)

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    async def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


class FastEmbedEmbeddings:
    """Local ONNX sentence embeddings via FastEmbed (no API key, no quota, CPU only).

    The model is downloaded from Hugging Face on first use and cached. The default
    multilingual MiniLM model gives 384-dimensional vectors and handles Urdu/Arabic.
    """

    name = "fastembed"

    def __init__(self, settings: Settings, model=None, dimensions: int | None = None) -> None:
        if model is None:  # real model; tests inject a stand-in
            from fastembed import TextEmbedding

            model = TextEmbedding(model_name=settings.fastembed_model)
            dimensions = TextEmbedding.get_embedding_size(settings.fastembed_model)
        self._model = model
        self.dimensions = int(dimensions or len(next(iter(model.embed(["probe"])))))

    def _embed_sync(self, texts: list[str], query: bool) -> list[list[float]]:
        fn = self._model.query_embed if query else self._model.passage_embed
        return [_normalize([float(x) for x in vec]) for vec in fn(texts)]

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return await asyncio.to_thread(self._embed_sync, texts, False)

    async def embed_query(self, text: str) -> list[float]:
        return (await asyncio.to_thread(self._embed_sync, [text], True))[0]


def build_embedder(settings: Settings) -> EmbeddingProvider:
    """Factory selecting the embedding backend from settings."""
    kind = settings.effective_embedding_provider
    if kind == "local":
        return LocalHashEmbeddings()
    if kind == "fastembed":
        return FastEmbedEmbeddings(settings)
    return GeminiEmbeddings(settings)
