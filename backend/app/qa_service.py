"""Question answering: runs the LangGraph pipeline and shapes the API response.

If the web-search agent is configured, it is used (the LLM decides about web search through
tool calling); otherwise the documents-only graph runs.
"""
from __future__ import annotations

import time

from . import tracing
from .container import Container
from .generation import REFUSAL_MESSAGE, source_id
from .schemas import AskResponse, RetrievedChunk, Usage, WebSource
from .utils import logger, request_id_var


class QAService:
    def __init__(self, c: Container) -> None:
        self.c = c

    def _chunks(self, state: dict) -> list[RetrievedChunk]:
        used = {h.chunk_id for h in state.get("context_hits") or state.get("shown") or []}
        return [
            RetrievedChunk(
                source_id=source_id(i), chunk_id=h.chunk_id, document_id=h.document_id, file_name=h.file_name,
                page=h.page, section=h.section, chunk_index=h.chunk_index, score=round(h.score, 4), text=h.text,
                keyword_match=round(h.lexical, 2), used_for_answer=h.chunk_id in used,
            )
            for i, h in enumerate(state.get("hits", []))
        ]

    async def ask(self, user_id: str, question: str, document_ids: list[str] | None) -> AskResponse:
        s = self.c.settings
        started = time.perf_counter()
        agent = self.c.agent_graph
        state = await (agent or self.c.qa_graph).ainvoke(
            {"user_id": user_id, "question": question, "document_ids": document_ids},
            config=tracing.graph_config("rag_agent_ask" if agent else "rag_ask", user_id),
        )
        chunks = self._chunks(state)
        latency = int((time.perf_counter() - started) * 1000)
        common = dict(retrieved_count=len(chunks), retrieved_chunks=chunks, similarity_threshold=s.similarity_threshold,
                      latency_ms=latency, request_id=request_id_var.get())

        if agent:  # ---- agent path: answer_source / web_sources / tools_used
            cited = set(state.get("cited_web", []))
            web_sources = [WebSource(source_id=r.source_id, title=r.title, url=r.url, snippet=r.snippet, cited=r.source_id in cited)
                           for r in state.get("web_results", [])]
            usage = Usage(prompt_tokens=state.get("prompt_tokens", 0), completion_tokens=state.get("completion_tokens", 0))
            self.c.metrics.record_question(latency, usage.prompt_tokens, usage.completion_tokens)
            return AskResponse(
                answer=state["answer_text"], refused=state["refused"], refusal_reason=state["refusal_reason"],
                citations=state["citations"], usage=usage, answer_source=state["answer_source"],
                tools_used=state.get("tools_used", []), web_sources=web_sources,
                web_search_ms=state.get("web_ms") if state.get("web_done") else None,
                web_results_filtered=state.get("web_filtered", 0), **common,
            )

        answer = state.get("answer")  # ---- documents-only path
        if answer is None:  # graph ended on a refusal branch
            reason = state["refusal_reason"]
            text = "Please upload a document first, then ask your question." if reason == "no_documents" else REFUSAL_MESSAGE
            self.c.metrics.record_question(latency, 0, 0)
            return AskResponse(answer=text, refused=True, refusal_reason=reason, citations=[], usage=Usage(),
                               answer_source="none", tools_used=["search_documents"], **common)
        self.c.metrics.record_question(latency, answer.prompt_tokens, answer.completion_tokens)
        logger.info("ask refused=%s reason=%s retrieved=%d latency_ms=%d", answer.refused, answer.reason, len(chunks), latency)
        return AskResponse(
            answer=answer.text, refused=answer.refused, refusal_reason=answer.reason, citations=answer.citations,
            usage=Usage(prompt_tokens=answer.prompt_tokens, completion_tokens=answer.completion_tokens),
            answer_source="none" if answer.refused else "documents", tools_used=["search_documents"], **common,
        )
