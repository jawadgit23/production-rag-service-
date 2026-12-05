"""Central configuration. All settings and constants live here.

Secrets (API keys, JWT secret) are read from environment variables or a local
``.env`` file that is git-ignored. Nothing secret is hard-coded.
"""
from __future__ import annotations

import secrets
from functools import lru_cache
from typing import Literal

from pydantic import SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from the environment (see ``.env.example``)."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "Production RAG Service"
    environment: Literal["development", "production", "test"] = "development"
    log_level: str = "INFO"
    allowed_origins: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]

    # --- Providers -------------------------------------------------------
    # "gemini" = hosted Gemini embeddings + LLM. "local" = offline hashing
    # embeddings + extractive answerer (used for tests/CI and key-less demos).
    # Preset: "gemini" = Gemini LLM + Gemini embeddings; "groq" = Groq LLM + local FastEmbed
    # embeddings (Groq has no embedding models); "local" = offline stand-ins for tests.
    # Override either half with LLM_PROVIDER / EMBEDDING_PROVIDER.
    provider: Literal["gemini", "groq", "local"] = "gemini"
    llm_provider: Literal["gemini", "groq", "local"] | None = None
    embedding_provider: Literal["gemini", "fastembed", "local"] | None = None
    groq_api_key: SecretStr | None = None
    # Groq model IDs change: check https://console.groq.com/docs/models
    groq_llm_model: str = "llama-3.3-70b-versatile"
    groq_judge_model: str | None = None  # defaults to groq_llm_model
    groq_base_url: str = "https://api.groq.com/openai/v1"
    # Local ONNX embedding model (no API key, runs on CPU, multilingual incl. Urdu/Arabic, 384 dims)
    fastembed_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    gemini_api_key: SecretStr | None = None
    # Model IDs change over time: verify against the provider's model list.
    gemini_embedding_model: str = "gemini-embedding-001"
    gemini_llm_model: str = "gemini-2.5-flash"
    embedding_dimensions: int = 768
    llm_temperature: float = 0.0
    llm_max_output_tokens: int = 1024
    # Optional USD price per 1M tokens, used only for the cost estimate metric.
    llm_input_price_per_m: float = 0.0
    llm_output_price_per_m: float = 0.0

    # --- Observability / evaluation (all optional) ------------------------
    # With both Langfuse keys set, every question is traced step by step.
    langfuse_public_key: SecretStr | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_host: str = "https://cloud.langfuse.com"
    ragas_judge_model: str = "gemini-2.5-flash"  # LLM used by RAGAS / LLM-as-judge

    # --- Agentic web search (Assignment 07) --------------------------------
    # The LLM decides through tool calling whether to call `web_search`. Needs a tool-calling LLM
    # (Groq) and a Tavily key; without them the tool is simply not offered.
    tavily_api_key: SecretStr | None = None
    tavily_base_url: str = "https://api.tavily.com"
    web_search_enabled: bool = True
    web_search_max_results: int = 5
    web_search_snippet_chars: int = 600

    # --- External-call resilience ---------------------------------------
    # Client-side throttle for LLM calls (0 = off). Free Gemini tier is ~15/min: use 12.
    llm_requests_per_minute: int = 0
    # How long to wait out a provider 429 ("retry in Ns"). 0 = fail fast (API requests);
    # the evaluation harness raises this so long runs survive rate limits.
    rate_limit_patience_seconds: float = 0.0
    external_timeout_seconds: float = 30.0
    external_max_retries: int = 3
    embedding_batch_size: int = 50
    embedding_concurrency: int = 4

    # --- Storage ---------------------------------------------------------
    qdrant_url: str | None = None
    qdrant_api_key: SecretStr | None = None
    qdrant_path: str = "./storage/qdrant"  # ":memory:" is supported for tests
    qdrant_collection: str = "document_chunks"
    database_path: str = "./storage/app.db"
    upload_dir: str = "./storage/uploads"

    # --- Ingestion -------------------------------------------------------
    max_upload_bytes: int = 20 * 1024 * 1024
    allowed_extensions: tuple[str, ...] = (".pdf", ".docx", ".txt", ".md")
    chunk_size_tokens: int = 300
    chunk_overlap_tokens: int = 50
    min_extracted_chars: int = 20

    # --- Retrieval / generation -----------------------------------------
    top_k: int = 5  # passages retrieved and shown in the UI
    # Only the best few passages that clear the threshold are sent to the LLM: fewer, more
    # relevant passages give focused answers (and fewer tokens).
    generation_top_k: int = 3
    # Hybrid retrieval: dense (meaning) + BM25 (exact words/numbers), fused with RRF.
    hybrid_enabled: bool = True
    lexical_min_coverage: float = 0.6   # share of query keywords a chunk must contain ...
    lexical_min_terms: int = 2          # ... and at least this many matched keywords
    rrf_k: int = 60
    # Calibrate with ``python -m evals.run_evaluation`` (threshold sweep).
    similarity_threshold: float = 0.45
    max_question_chars: int = 1000

    # --- Security --------------------------------------------------------
    # No hard-coded default. Set JWT_SECRET in the environment (required when ENVIRONMENT=production);
    # in development a random per-process secret is generated (sessions end when the server restarts).
    jwt_secret: SecretStr | None = None
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 720
    rate_limit_requests: int = 30
    rate_limit_window_seconds: int = 60

    @model_validator(mode="after")
    def _ensure_jwt_secret(self) -> "Settings":
        placeholder = {"", "change-me", "changeme", "dev-only-change-me"}
        value = self.jwt_secret.get_secret_value() if self.jwt_secret else ""
        if value in placeholder or len(value) < 16:
            if self.environment == "production":
                raise ValueError("JWT_SECRET must be set to a long random value in production (e.g. `openssl rand -hex 32`).")
            self.jwt_secret = SecretStr(secrets.token_urlsafe(32))  # dev only: random per process
        return self

    @property
    def agent_active(self) -> bool:
        """True when the tool-calling web-search agent can run."""
        return self.effective_llm_provider == "groq" and self.web_search_enabled and self.tavily_api_key is not None

    @property
    def effective_llm_provider(self) -> str:
        """Which LLM backend is active (explicit override, else the preset)."""
        return self.llm_provider or self.provider

    @property
    def effective_embedding_provider(self) -> str:
        """Which embedding backend is active (explicit override, else the preset)."""
        return self.embedding_provider or {"gemini": "gemini", "groq": "fastembed", "local": "local"}[self.provider]

    @property
    def provider_label(self) -> str:
        """Human-readable pair, e.g. ``llm=groq, embeddings=fastembed``."""
        return f"llm={self.effective_llm_provider}, embeddings={self.effective_embedding_provider}"


@lru_cache
def get_settings() -> Settings:
    """Return cached settings (clear the cache in tests after changing env)."""
    return Settings()
