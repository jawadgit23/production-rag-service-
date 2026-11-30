"""Query embedding, filtered vector search and the relevance decision."""
from __future__ import annotations

from dataclasses import dataclass

from .config import Settings
from .hybrid import BM25, coverage, rrf, tokenize
from .ingestion.embeddings import EmbeddingProvider
from .ingestion.storage import Hit, VectorStore


def select_context(hits: list[Hit], threshold: float, max_chunks: int) -> list[Hit]:
    """Passages actually sent to the LLM: those at/above the threshold, best first, at most ``max_chunks``.

    ``hits`` is sorted by score, so the result is always a prefix of ``hits`` and the
    source ids S1..Sn used in the prompt match the first n retrieved chunks.
    """
    return [h for h in hits if h.score >= threshold][:max_chunks]


@dataclass
class RetrievalResult:
    hits: list[Hit]
    sufficient: bool  # True when the best score reaches the calibrated threshold
    context_hits: list[Hit] | None = None  # subset sent to the LLM


class Retriever:
    """Hybrid retrieval: dense Qdrant search + BM25 keyword search, fused with RRF."""

    def __init__(self, settings: Settings, embedder: EmbeddingProvider, store: VectorStore) -> None:
        self.settings, self.embedder, self.store = settings, embedder, store

    async def retrieve(self, question: str, *, user_id: str, document_ids: list[str] | None = None) -> RetrievalResult:
        s = self.settings
        vector = await self.embedder.embed_query(question)
        pool = max(s.top_k * 3, 15)
        dense = await self.store.search(vector, user_id=user_id, document_ids=document_ids, top_k=pool)
        if not s.hybrid_enabled:
            context = select_context(dense[: s.top_k], s.similarity_threshold, s.generation_top_k)
            return RetrievalResult(dense[: s.top_k], bool(context), context)

        # --- keyword side: BM25 over every chunk in scope -----------------------------
        q_terms = tokenize(question)
        chunks = await self.store.scroll_chunks(user_id, document_ids)
        by_id = {h.chunk_id: h for h in chunks}
        lex_rank: list[str] = []
        cover: dict[str, tuple[float, int, bool]] = {}
        if q_terms and chunks:
            doc_terms = [tokenize(f"{c.section or ''} {c.text}") for c in chunks]
            bm25 = BM25(doc_terms)
            scored = sorted(zip(bm25.scores(q_terms), range(len(chunks))), reverse=True)
            lex_rank = [chunks[i].chunk_id for sc, i in scored[:pool] if sc > 0]
            cover = {c.chunk_id: coverage(q_terms, dt) for c, dt in zip(chunks, doc_terms)}

        # --- fuse -----------------------------------------------------------------------
        dense_by_id = {h.chunk_id: h for h in dense}
        fused = rrf([[h.chunk_id for h in dense], lex_rank], s.rrf_k)
        order = sorted(fused, key=lambda cid: fused[cid], reverse=True)[: max(s.top_k, 1)]
        missing = [cid for cid in order if cid not in dense_by_id]
        extra = await self.store.cosine_scores(missing, vector)  # cosine for keyword-only candidates
        top: list[Hit] = []
        for cid in order:
            h = dense_by_id.get(cid) or by_id[cid]
            h.score = dense_by_id[cid].score if cid in dense_by_id else extra.get(cid, 0.0)
            cov, matched, numbers_ok = cover.get(cid, (0.0, 0, False))
            h.lexical = cov
            h.lexical_ok = numbers_ok and cov >= s.lexical_min_coverage and matched >= s.lexical_min_terms
            top.append(h)

        # --- relevance gate: meaning OR strong keyword evidence -----------------------
        context = [h for h in top if h.score >= s.similarity_threshold or h.lexical_ok][: s.generation_top_k]
        used = {h.chunk_id for h in context}
        hits = context + [h for h in top if h.chunk_id not in used]  # used passages first => ids S1..Sn match the prompt
        return RetrievalResult(hits, bool(context), context)
