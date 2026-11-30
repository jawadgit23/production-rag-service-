"""Document lifecycle: ingest, list, get and delete (all business logic)."""
from __future__ import annotations

import asyncio
import sqlite3
import uuid
from pathlib import Path

from fastapi import UploadFile

from .container import Container
from .database import utc_now
from .errors import AppError, BadRequest, Conflict, NotFound
from .guardrails import scan_document_text
from .ingestion.chunking import chunk_sections
from .ingestion.extraction import extract
from .ingestion.upload import read_limited, validate_upload
from .schemas import DocumentOut
from .utils import logger


def to_out(rec: dict) -> DocumentOut:
    """Convert a DB row into the public schema."""
    return DocumentOut(
        document_id=rec["document_id"], file_name=rec["file_name"], file_type=rec["file_type"],
        file_size=rec["file_size"], upload_date=rec["upload_date"], status=rec["status"],
        chunk_count=rec["chunk_count"], page_count=rec["page_count"],
        warnings=[w for w in (rec["warnings"] or "").split("\n") if w], error=rec["error"],
    )


class DocumentService:
    def __init__(self, c: Container) -> None:
        self.c = c

    async def ingest(self, user_id: str, file: UploadFile) -> DocumentOut:
        """Validate -> dedupe -> extract -> chunk -> embed -> store -> mark ready."""
        s = self.c.settings
        data = await read_limited(file, s.max_upload_bytes)
        up = validate_upload(file.filename, data, s.allowed_extensions)

        existing = await asyncio.to_thread(self.c.db.find_by_hash, user_id, up.sha256)
        if existing and existing["status"] != "failed":
            raise Conflict(f"This file was already uploaded as '{existing['file_name']}'.")
        if existing:  # allow re-upload after a failed attempt
            await asyncio.to_thread(self.c.db.delete_document, existing["document_id"])

        doc_id = uuid.uuid4().hex
        path = Path(s.upload_dir) / f"{doc_id}{up.extension}"  # never derived from the user's filename
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "document_id": doc_id, "user_id": user_id, "file_name": up.display_name, "file_hash": up.sha256,
            "file_type": up.extension.lstrip("."), "file_size": len(up.data), "storage_path": str(path),
            "upload_date": utc_now(), "status": "processing", "chunk_count": 0, "page_count": None,
            "warnings": "", "error": None,
        }
        try:
            await asyncio.to_thread(self.c.db.add_document, record)  # unique(user, hash) guards races
        except sqlite3.IntegrityError as exc:
            raise Conflict("This file was already uploaded.") from exc
        await asyncio.to_thread(path.write_bytes, up.data)

        try:
            result = await asyncio.to_thread(extract, path, up.extension, s.min_extracted_chars)
            chunks = chunk_sections(result.sections, s.chunk_size_tokens, s.chunk_overlap_tokens)
            warnings = list(result.warnings)
            if scan_document_text("\n".join(sec.text for sec in result.sections)):
                warnings.append("Instruction-like text was found; it is treated strictly as data.")
                logger.warning("Document %s flagged for instruction-like content", doc_id)
            vectors = await self.c.embedder.embed_documents([ch.embedding_text for ch in chunks])
            await self.c.store.upsert_chunks(
                user_id=user_id, document_id=doc_id, file_name=up.display_name, chunks=chunks, vectors=vectors
            )
            await asyncio.to_thread(
                self.c.db.update_document, doc_id, status="ready", chunk_count=len(chunks),
                page_count=result.page_count, warnings="\n".join(warnings),
            )
        except Exception as exc:
            await self._cleanup_failed(user_id, doc_id, path, exc)
            if isinstance(exc, AppError):
                raise
            logger.exception("Ingestion failed for %s", doc_id)
            raise BadRequest("The file could not be processed.") from exc
        rec = await asyncio.to_thread(self.c.db.get_document, user_id, doc_id)
        return to_out(rec)

    async def _cleanup_failed(self, user_id: str, doc_id: str, path: Path, exc: Exception) -> None:
        """Roll back partial ingestion: vectors, file and row."""
        try:
            await self.c.store.delete_document(doc_id, user_id)
        except AppError:
            logger.error("Could not clean vectors of failed document %s", doc_id)
        path.unlink(missing_ok=True)
        await asyncio.to_thread(self.c.db.delete_document, doc_id)

    async def list(self, user_id: str) -> list[DocumentOut]:
        return [to_out(r) for r in await asyncio.to_thread(self.c.db.list_documents, user_id)]

    async def get(self, user_id: str, document_id: str) -> DocumentOut:
        rec = await asyncio.to_thread(self.c.db.get_document, user_id, document_id)
        if not rec:
            raise NotFound("Document not found.")
        return to_out(rec)

    async def delete(self, user_id: str, document_id: str) -> None:
        """Delete vectors, file and record. Never reports success if vectors remain."""
        rec = await asyncio.to_thread(self.c.db.get_document, user_id, document_id)
        if not rec:
            raise NotFound("Document not found.")
        await asyncio.to_thread(self.c.db.update_document, document_id, status="deleting")  # retryable state
        await self.c.store.delete_document(document_id, user_id)  # raises 503 on failure
        Path(rec["storage_path"]).unlink(missing_ok=True)
        await asyncio.to_thread(self.c.db.delete_document, document_id)
