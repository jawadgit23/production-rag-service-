"""Dependency container wiring settings, storage and providers together."""
from __future__ import annotations

from dataclasses import dataclass

from .config import Settings
from .database import Database
from .generation import LLMProvider, build_llm
from .ingestion.embeddings import EmbeddingProvider, build_embedder
from .ingestion.storage import VectorStore
from .agent import build_agent_graph
from .pipeline import build_qa_graph
from .ratelimit import Metrics, RateLimiter
from .retrieval import Retriever
from .web_search import build_web_search


@dataclass
class Container:
    settings: Settings
    db: Database
    embedder: EmbeddingProvider
    llm: LLMProvider
    store: VectorStore
    retriever: Retriever
    limiter: RateLimiter
    metrics: Metrics
    qa_graph: object  # compiled LangGraph (documents only)
    agent_graph: object | None = None  # compiled LangGraph with the web_search tool (None = disabled)


def build_container(settings: Settings) -> Container:
    """Create all long-lived components (called once at startup)."""
    embedder = build_embedder(settings)
    store = VectorStore(settings, embedder.dimensions)
    db, llm = Database(settings.database_path), build_llm(settings)
    retriever = Retriever(settings, embedder, store)
    return Container(
        settings=settings, db=db, embedder=embedder, llm=llm, store=store, retriever=retriever,
        limiter=RateLimiter(settings.rate_limit_requests, settings.rate_limit_window_seconds),
        metrics=Metrics(), qa_graph=build_qa_graph(settings, db, retriever, llm),
        agent_graph=build_agent_graph(settings, db, retriever, llm, build_web_search(settings)) if settings.agent_active else None,
    )
