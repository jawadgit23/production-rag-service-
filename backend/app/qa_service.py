"""Question answering: runs the LangGraph pipeline and shapes the API response."""
from __future__ import annotations

import time

from . import tracing
from .container import Container
from .generation import REFUSAL_MESSAGE, source_id
from .schemas import AskResponse, RetrievedChunk, Usage
from .utils import logger, request_id_var


class QAService:
    def __init__(self, c: Container) -> None:
        self.c = c

    async def ask(self, user_id: str, question: str, document_ids: list[str] | None) -> AskResponse:
        s = self.c.settings
        started = time.perf_counter()
        state = await self.c.qa_graph.ainvoke(
            {"user_id": user_id, "question": question, "document_ids": document_ids},
            config=tracing.graph_config("rag_ask", user_id),
        )
        used = {h.chunk_id for h in state.get("context_hits", [])}
        chunks = [
            RetrievedChunk(
                source_id=source_id(i), chunk_id=h.chunk_id, document_id=h.document_id, file_name=h.file_name,
                page=h.page, section=h.section, chunk_index=h.chunk_index, score=round(h.score, 4), text=h.text,
                keyword_match=round(h.lexical, 2), used_for_answer=h.chunk_id in used,
            )
            for i, h in enumerate(state.get("hits", []))
        ]
        latency = int((time.perf_counter() - started) * 1000)
        answer = state.get("answer")
        if answer is None:  # graph ended on a refusal branch
            reason = state["refusal_reason"]
            text = "Please upload a document first, then ask your question." if reason == "no_documents" else REFUSAL_MESSAGE
            self.c.metrics.record_question(latency, 0, 0)
            return AskResponse(
                answer=text, refused=True, refusal_reason=reason, citations=[], retrieved_count=len(chunks),
                retrieved_chunks=chunks, similarity_threshold=s.similarity_threshold, latency_ms=latency,
                usage=Usage(), request_id=request_id_var.get(),
            )
        self.c.metrics.record_question(latency, answer.prompt_tokens, answer.completion_tokens)
        logger.info("ask refused=%s reason=%s retrieved=%d latency_ms=%d", answer.refused, answer.reason, len(chunks), latency)
        return AskResponse(
            answer=answer.text, refused=answer.refused, refusal_reason=answer.reason, citations=answer.citations,
            retrieved_count=len(chunks), retrieved_chunks=chunks, similarity_threshold=s.similarity_threshold,
            latency_ms=latency, usage=Usage(prompt_tokens=answer.prompt_tokens, completion_tokens=answer.completion_tokens),
            request_id=request_id_var.get(),
        )
