"""The question-answering workflow as a LangGraph ``StateGraph``.

    START -> validate_and_scope -+-> retrieve -+-> generate --------> END
                                 |             '-> below_threshold -> END
                                 '-> no_documents ------------------> END

Each node is a small async function over a shared state; the conditional edges
are the refusal logic made explicit, and every node becomes a traced span when
Langfuse is enabled.
"""
from __future__ import annotations

import asyncio
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from .config import Settings
from .database import Database
from .errors import NotFound
from .generation import Answer, LLMProvider, generate_answer
from .guardrails import validate_question
from .ingestion.storage import Hit
from .retrieval import Retriever


class QAState(TypedDict, total=False):
    """Shared state flowing through the graph."""

    user_id: str
    question: str
    document_ids: list[str] | None
    ready_ids: list[str]
    hits: list[Hit]
    context_hits: list[Hit]
    sufficient: bool
    answer: Answer
    refusal_reason: str


def make_scope_node(settings: Settings, db: Database):
    """Input guardrails + ownership check; decides which documents may be searched.

    Shared by the plain QA graph and the web-search agent graph.
    """

    async def validate_and_scope(state: QAState) -> dict[str, Any]:
        """Input guardrails + ownership check; decide which documents may be searched."""
        question = validate_question(state["question"], settings.max_question_chars)
        docs = await asyncio.to_thread(db.list_documents, state["user_id"])
        owned = {d["document_id"] for d in docs}
        ready = {d["document_id"] for d in docs if d["status"] == "ready"}
        wanted = state.get("document_ids")
        if wanted:  # unknown OR foreign ids both look like 404
            missing = [d for d in wanted if d not in owned]
            if missing:
                raise NotFound(f"Document not found: {missing[0]}")
            ready &= set(wanted)
        return {"question": question, "ready_ids": sorted(ready)}

    return validate_and_scope


def build_qa_graph(settings: Settings, db: Database, retriever: Retriever, llm: LLMProvider):
    """Compile the QA graph (called once at startup)."""

    validate_and_scope = make_scope_node(settings, db)

    def after_scope(state: QAState) -> str:
        return "retrieve" if state["ready_ids"] else "no_documents"

    async def no_documents(state: QAState) -> dict[str, Any]:
        return {"refusal_reason": "no_documents", "hits": []}

    async def retrieve(state: QAState) -> dict[str, Any]:
        """Embed the query and run the owner-filtered Qdrant search."""
        result = await retriever.retrieve(state["question"], user_id=state["user_id"], document_ids=state["ready_ids"])
        return {"hits": result.hits, "context_hits": result.context_hits or [], "sufficient": result.sufficient}

    def after_retrieve(state: QAState) -> str:
        return "generate" if state["sufficient"] else "below_threshold"

    async def below_threshold(state: QAState) -> dict[str, Any]:
        return {"refusal_reason": "below_similarity_threshold"}

    async def generate(state: QAState) -> dict[str, Any]:
        """Grounded generation + citation / refusal / leak validation."""
        secrets = [settings.jwt_secret.get_secret_value()]
        for key in (settings.gemini_api_key, settings.groq_api_key):
            if key:
                secrets.append(key.get_secret_value())
        return {"answer": await generate_answer(llm, state["question"], state["context_hits"], secrets)}

    g = StateGraph(QAState)
    for name, fn in [("validate_and_scope", validate_and_scope), ("no_documents", no_documents), ("retrieve", retrieve),
                     ("below_threshold", below_threshold), ("generate", generate)]:
        g.add_node(name, fn)
    g.add_edge(START, "validate_and_scope")
    g.add_conditional_edges("validate_and_scope", after_scope, {"retrieve": "retrieve", "no_documents": "no_documents"})
    g.add_conditional_edges("retrieve", after_retrieve, {"generate": "generate", "below_threshold": "below_threshold"})
    for end_node in ("no_documents", "below_threshold", "generate"):
        g.add_edge(end_node, END)
    return g.compile()
