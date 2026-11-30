"""Tests for the Groq LLM, FastEmbed embeddings and provider presets (no network needed)."""
from __future__ import annotations

import asyncio

import httpx
import pytest

from app.config import Settings
from app.errors import ServiceUnavailable
from app.generation import GroqLLM, build_llm
from app.ingestion.embeddings import FastEmbedEmbeddings, build_embedder
from app.utils import rate_limit_delay


def groq_settings(**kw) -> Settings:
    return Settings(_env_file=None, provider="groq", groq_api_key="gsk_test_key_123", groq_llm_model="test-model-x",
                    external_max_retries=2, **kw)


def ok_payload(text="The GIL allows one thread [S1]."):
    return {"choices": [{"message": {"content": text}}], "usage": {"prompt_tokens": 120, "completion_tokens": 9}}


def test_provider_presets():
    g = Settings(_env_file=None, provider="groq")
    assert (g.effective_llm_provider, g.effective_embedding_provider) == ("groq", "fastembed")
    assert Settings(_env_file=None, provider="gemini").effective_embedding_provider == "gemini"
    assert Settings(_env_file=None, provider="local").effective_llm_provider == "local"
    mixed = Settings(_env_file=None, provider="gemini", llm_provider="groq", embedding_provider="fastembed")
    assert mixed.provider_label == "llm=groq, embeddings=fastembed"


def test_groq_request_shape_and_usage():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["auth"] = request.headers["authorization"]
        seen["url"] = str(request.url)
        seen["body"] = request.read().decode()
        return httpx.Response(200, json=ok_payload())

    llm = GroqLLM(groq_settings(), transport=httpx.MockTransport(handler))
    res = asyncio.run(llm.generate("sys", "prompt"))
    assert res.text.endswith("[S1].") and (res.prompt_tokens, res.completion_tokens) == (120, 9)
    assert seen["url"].endswith("/openai/v1/chat/completions")
    assert seen["auth"] == "Bearer gsk_test_key_123"
    assert '"test-model-x"' in seen["body"] and '"temperature":0.0' in seen["body"].replace(" ", "")


def test_groq_waits_out_429_when_patient(monkeypatch):
    from app import utils
    calls, sleeps = [], []

    async def fake_sleep(s): sleeps.append(s)
    monkeypatch.setattr(utils.asyncio, "sleep", fake_sleep)

    def handler(request):
        calls.append(1)
        if len(calls) == 1:
            return httpx.Response(429, json={"error": {"message": "Rate limit reached. Please try again in 7.5s."}})
        return httpx.Response(200, json=ok_payload())

    llm = GroqLLM(groq_settings(rate_limit_patience_seconds=60), transport=httpx.MockTransport(handler))
    assert asyncio.run(llm.generate("s", "p")).text and len(calls) == 2 and sleeps[0] >= 7.5


def test_groq_errors_become_503(monkeypatch):
    from app import utils

    async def fake_sleep(s): pass
    monkeypatch.setattr(utils.asyncio, "sleep", fake_sleep)
    for status in (401, 500):
        llm = GroqLLM(groq_settings(), transport=httpx.MockTransport(lambda r, s=status: httpx.Response(s, json={"error": "x"})))
        with pytest.raises(ServiceUnavailable):
            asyncio.run(llm.generate("s", "p"))


def test_groq_requires_key():
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        GroqLLM(Settings(_env_file=None, provider="groq", groq_api_key=None))


def test_build_llm_selects_groq():
    assert build_llm(groq_settings()).name == "groq"


def test_groq_retry_hint_parsing():
    assert rate_limit_delay(Exception("429 ... Please try again in 7.5s")) == 7.5
    assert rate_limit_delay(Exception("429 ... Please try again in 1m2.5s")) == 62.5
    assert rate_limit_delay(Exception("HTTP 429: busy retry in 12s")) == 12.0


class StubModel:
    """Stand-in for fastembed.TextEmbedding (the real model needs a download)."""
    def passage_embed(self, texts): return [[3.0, 4.0, 0.0] for _ in texts]
    def query_embed(self, texts): return [[0.0, 2.0, 0.0] for _ in texts]
    def embed(self, texts): return self.passage_embed(texts)


def test_fastembed_wrapper_normalises_and_uses_query_and_passage_modes():
    emb = FastEmbedEmbeddings(Settings(_env_file=None, provider="groq"), model=StubModel(), dimensions=3)
    docs = asyncio.run(emb.embed_documents(["a", "b"]))
    q = asyncio.run(emb.embed_query("q"))
    assert emb.dimensions == 3 and docs[0] == pytest.approx([0.6, 0.8, 0.0]) and q == pytest.approx([0.0, 1.0, 0.0])


def test_vector_store_rejects_dimension_change(tmp_path):
    from app.ingestion.storage import VectorStore
    s = Settings(_env_file=None, provider="local", qdrant_path=str(tmp_path / "q"))
    VectorStore(s, 384).client.close()
    with pytest.raises(RuntimeError, match="re-embedding"):
        VectorStore(s, 768)


def test_unknown_model_fails_fast_with_clear_message():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(404, json={"error": {"code": "model_not_found"}})

    llm = GroqLLM(groq_settings(), transport=httpx.MockTransport(handler))
    with pytest.raises(ServiceUnavailable, match="list_groq_models"):
        asyncio.run(llm.generate("s", "p"))
    assert len(calls) == 1  # no pointless retries
