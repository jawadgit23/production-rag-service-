"""Question-answering endpoint."""
from __future__ import annotations

from fastapi import APIRouter, Depends

from ..qa_service import QAService
from ..schemas import AskRequest, AskResponse, ErrorResponse
from .deps import qa_service, rate_limited_user

router = APIRouter(prefix="/api/chat", tags=["chat"])


@router.post(
    "/ask", response_model=AskResponse, summary="Ask a question about your documents",
    responses={400: {"model": ErrorResponse, "description": "Blocked by a guardrail"},
               401: {"model": ErrorResponse}, 404: {"model": ErrorResponse}, 422: {"model": ErrorResponse},
               429: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
)
async def ask(body: AskRequest, user_id: str = Depends(rate_limited_user), svc: QAService = Depends(qa_service)):
    """Returns a cited answer, or a clear refusal, plus every retrieved chunk with its similarity score."""
    return await svc.ask(user_id, body.question, body.document_ids)
