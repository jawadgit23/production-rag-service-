"""Qdrant vector store wrapper (chunk vectors + payload metadata)."""
from __future__ import annotations

import asyncio
import threading
import uuid
from dataclasses import dataclass
from typing import Any

from qdrant_client import QdrantClient, models

from ..config import Settings
from ..errors import ServiceUnavailable
from ..utils import logger
from .chunking import Chunk


@dataclass
class Hit:
    chunk_id: str
    document_id: str
    file_name: str
    page: int | None
    section: str | None
    chunk_index: int
    text: str
    score: float
    lexical: float = 0.0       # share of query keywords found in this chunk
    lexical_ok: bool = False   # keyword evidence strong enough to count as relevant


class VectorStore:
    """Async facade over a (sync) Qdrant client, run in worker threads."""

    def __init__(self, settings: Settings, dimensions: int) -> None:
        self.collection = settings.qdrant_collection
        self.dimensions = dimensions
        self._lock = threading.Lock()  # local-mode Qdrant is not thread-safe
        if settings.qdrant_url:
            key = settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key else None
            self.client = QdrantClient(url=settings.qdrant_url, api_key=key, timeout=int(settings.external_timeout_seconds))
            self._remote = True
        elif settings.qdrant_path == ":memory:":
            self.client, self._remote = QdrantClient(":memory:"), False
        else:
            self.client, self._remote = QdrantClient(path=settings.qdrant_path), False
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        existing = {c.name for c in self.client.get_collections().collections}
        if self.collection in existing:
            size = self.client.get_collection(self.collection).config.params.vectors.size
            if size != self.dimensions:
                raise RuntimeError(
                    f"Qdrant collection '{self.collection}' stores {size}-dimensional vectors but the current "
                    f"embedding model produces {self.dimensions}. Changing the embedding model requires "
                    "re-embedding: delete backend/storage (or the collection) and upload your documents again."
                )
        if self.collection not in existing:
            self.client.create_collection(
                self.collection,
                vectors_config=models.VectorParams(size=self.dimensions, distance=models.Distance.COSINE),
            )
        if self._remote:  # payload indexes speed up the mandatory owner filter
            for field in ("user_id", "document_id"):
                self.client.create_payload_index(self.collection, field, models.PayloadSchemaType.KEYWORD)

    async def _run(self, fn, *args, **kwargs):
        def locked():
            with self._lock:
                return fn(*args, **kwargs)

        try:
            return await asyncio.to_thread(locked)
        except Exception as exc:  # noqa: BLE001
            logger.error("Vector store error: %s", type(exc).__name__)
            raise ServiceUnavailable("The vector database is currently unavailable.") from exc

    async def ping(self) -> bool:
        try:
            await self._run(self.client.get_collections)
            return True
        except ServiceUnavailable:
            return False

    async def upsert_chunks(
        self, *, user_id: str, document_id: str, file_name: str, chunks: list[Chunk], vectors: list[list[float]]
    ) -> None:
        """Store chunk vectors with full metadata for citations and filtering."""
        points = [
            models.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{document_id}:{c.index}")),
                vector=v,
                payload={
                    "chunk_id": f"{document_id}:{c.index}", "document_id": document_id, "user_id": user_id,
                    "file_name": file_name, "page": c.page, "section": c.section,
                    "chunk_index": c.index, "text": c.text,
                },
            )
            for c, v in zip(chunks, vectors)
        ]
        for i in range(0, len(points), 64):
            await self._run(self.client.upsert, self.collection, points=points[i : i + 64], wait=True)

    @staticmethod
    def _filter(user_id: str, document_ids: list[str] | None) -> models.Filter:
        must: list[Any] = [models.FieldCondition(key="user_id", match=models.MatchValue(value=user_id))]
        if document_ids:
            must.append(models.FieldCondition(key="document_id", match=models.MatchAny(any=document_ids)))
        return models.Filter(must=must)

    async def search(self, vector: list[float], *, user_id: str, document_ids: list[str] | None, top_k: int) -> list[Hit]:
        """Top-K cosine search, always scoped to the owner (server-side access control)."""
        resp = await self._run(
            self.client.query_points, self.collection, query=vector, limit=top_k,
            query_filter=self._filter(user_id, document_ids), with_payload=True,
        )
        return [
            Hit(
                chunk_id=p.payload["chunk_id"], document_id=p.payload["document_id"], file_name=p.payload["file_name"],
                page=p.payload.get("page"), section=p.payload.get("section"), chunk_index=p.payload["chunk_index"],
                text=p.payload["text"], score=float(p.score),
            )
            for p in resp.points
        ]

    async def scroll_chunks(self, user_id: str, document_ids: list[str] | None) -> list[Hit]:
        """All chunks in scope (owner-filtered), without vectors; used for keyword scoring."""
        flt = self._filter(user_id, document_ids)

        def run():
            out, offset = [], None
            while True:
                pts, offset = self.client.scroll(self.collection, scroll_filter=flt, limit=256, offset=offset,
                                                 with_payload=True, with_vectors=False)
                out.extend(pts)
                if offset is None:
                    return out

        return [
            Hit(chunk_id=p.payload["chunk_id"], document_id=p.payload["document_id"], file_name=p.payload["file_name"],
                page=p.payload.get("page"), section=p.payload.get("section"), chunk_index=p.payload["chunk_index"],
                text=p.payload["text"], score=0.0)
            for p in await self._run(run)
        ]

    async def cosine_scores(self, chunk_ids: list[str], vector: list[float]) -> dict[str, float]:
        """Cosine similarity of specific stored chunks to a query vector (vectors are L2-normalised)."""
        if not chunk_ids:
            return {}
        ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, cid)) for cid in chunk_ids]
        pts = await self._run(self.client.retrieve, self.collection, ids=ids, with_vectors=True, with_payload=["chunk_id"])
        return {p.payload["chunk_id"]: float(sum(a * b for a, b in zip(p.vector, vector))) for p in pts}

    async def count_document(self, document_id: str, user_id: str) -> int:
        res = await self._run(
            self.client.count, self.collection, count_filter=self._filter(user_id, [document_id]), exact=True
        )
        return res.count

    async def delete_document(self, document_id: str, user_id: str) -> None:
        """Delete all vectors of a document and verify none remain."""
        await self._run(
            self.client.delete, self.collection,
            points_selector=models.FilterSelector(filter=self._filter(user_id, [document_id])), wait=True,
        )
        remaining = await self.count_document(document_id, user_id)
        if remaining:
            raise ServiceUnavailable(f"Vector deletion incomplete ({remaining} vectors remain). Retry the delete.")
