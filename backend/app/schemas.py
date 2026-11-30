"""Pydantic request/response models (also drive the OpenAPI docs)."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, EmailStr, Field

DocStatus = Literal["processing", "ready", "failed", "deleting"]


class ErrorBody(BaseModel):
    code: str
    message: str
    request_id: str


class ErrorResponse(BaseModel):
    """Every non-2xx response uses this envelope."""

    error: ErrorBody
    model_config = ConfigDict(
        json_schema_extra={"example": {"error": {"code": "conflict", "message": "This file was already uploaded.", "request_id": "3f2a9c1e"}}}
    )


class SignupRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)
    model_config = ConfigDict(json_schema_extra={"example": {"email": "student@example.com", "password": "correct-horse-battery"}})


class UserOut(BaseModel):
    user_id: str
    email: str


class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"


class DocumentOut(BaseModel):
    document_id: str
    file_name: str
    file_type: str
    file_size: int
    upload_date: str
    status: DocStatus
    chunk_count: int = 0
    page_count: int | None = None
    warnings: list[str] = []
    error: str | None = None
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "document_id": "b1c5…", "file_name": "chunking_guide.docx", "file_type": "docx",
                "file_size": 38211, "upload_date": "2026-11-23T10:15:00+00:00", "status": "ready",
                "chunk_count": 6, "page_count": None, "warnings": [], "error": None,
            }
        }
    )


class AskRequest(BaseModel):
    question: str = Field(description="Natural-language question about the uploaded documents.")
    document_ids: list[str] | None = Field(default=None, description="Optionally restrict the search to these documents.")
    model_config = ConfigDict(
        json_schema_extra={"example": {"question": "What overlap is recommended between chunks?", "document_ids": None}}
    )


class Citation(BaseModel):
    source_id: str
    chunk_id: str
    document_id: str
    file_name: str
    page: int | None = None
    section: str | None = None
    score: float


class RetrievedChunk(BaseModel):
    source_id: str
    chunk_id: str
    document_id: str
    file_name: str
    page: int | None = None
    section: str | None = None
    chunk_index: int
    score: float = Field(description="Cosine similarity (vector closeness, NOT a probability of correctness).")
    text: str
    keyword_match: float = Field(0.0, description="Share of the question's keywords found in this passage (hybrid search).")
    used_for_answer: bool = Field(False, description="True if this passage was sent to the language model.")


class Usage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0


class AskResponse(BaseModel):
    answer: str
    refused: bool
    refusal_reason: str | None = None
    citations: list[Citation]
    retrieved_count: int
    retrieved_chunks: list[RetrievedChunk]
    similarity_threshold: float
    latency_ms: int
    usage: Usage
    request_id: str
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "answer": "A 10 to 15 percent overlap is recommended [S1].", "refused": False, "refusal_reason": None,
                "citations": [{"source_id": "S1", "chunk_id": "doc1:3", "document_id": "doc1", "file_name": "chunking_guide.docx",
                               "page": None, "section": "Overlap", "score": 0.71}],
                "retrieved_count": 5, "retrieved_chunks": [], "similarity_threshold": 0.45, "latency_ms": 840,
                "usage": {"prompt_tokens": 900, "completion_tokens": 40}, "request_id": "3f2a9c1e",
            }
        }
    )


class HealthOut(BaseModel):
    status: Literal["ok", "degraded"]
    provider: str
    vector_store: bool
    database: bool
