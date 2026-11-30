"""Shared route dependencies."""
from __future__ import annotations

from fastapi import Depends, Request

from ..auth import current_user_id
from ..container import Container
from ..document_service import DocumentService
from ..qa_service import QAService


def get_container(request: Request) -> Container:
    return request.app.state.container


async def rate_limited_user(
    user_id: str = Depends(current_user_id), c: Container = Depends(get_container)
) -> str:
    """Authenticated user id, after applying the per-user rate limit."""
    c.limiter.check(user_id)
    return user_id


def doc_service(c: Container = Depends(get_container)) -> DocumentService:
    return DocumentService(c)


def qa_service(c: Container = Depends(get_container)) -> QAService:
    return QAService(c)
