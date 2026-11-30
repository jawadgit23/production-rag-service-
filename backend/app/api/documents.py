"""Document endpoints (thin: validate, call the service, return)."""
from __future__ import annotations

from fastapi import APIRouter, Depends, File, Response, UploadFile, status

from ..document_service import DocumentService
from ..schemas import DocumentOut, ErrorResponse
from .deps import doc_service, rate_limited_user

router = APIRouter(prefix="/api/documents", tags=["documents"])
_ERR = {401: {"model": ErrorResponse}}


@router.post(
    "/upload", response_model=DocumentOut, status_code=status.HTTP_201_CREATED, summary="Upload and ingest a document",
    responses={**_ERR, 400: {"model": ErrorResponse, "description": "Empty, corrupt or no extractable text"},
               409: {"model": ErrorResponse, "description": "Duplicate file"},
               413: {"model": ErrorResponse}, 415: {"model": ErrorResponse, "description": "Unsupported type"},
               429: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
)
async def upload(file: UploadFile = File(...), user_id: str = Depends(rate_limited_user),
                 svc: DocumentService = Depends(doc_service)) -> DocumentOut:
    """Upload a PDF, DOCX, TXT or MD file (multipart/form-data). Returns the ready document."""
    return await svc.ingest(user_id, file)


@router.get("", response_model=list[DocumentOut], responses=_ERR, summary="List my documents")
async def list_documents(user_id: str = Depends(rate_limited_user), svc: DocumentService = Depends(doc_service)):
    return await svc.list(user_id)


@router.get("/{document_id}", response_model=DocumentOut, responses={**_ERR, 404: {"model": ErrorResponse}},
            summary="Get document details")
async def get_document(document_id: str, user_id: str = Depends(rate_limited_user),
                       svc: DocumentService = Depends(doc_service)):
    return await svc.get(user_id, document_id)


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT,
               responses={**_ERR, 404: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
               summary="Delete a document and all its vectors")
async def delete_document(document_id: str, user_id: str = Depends(rate_limited_user),
                          svc: DocumentService = Depends(doc_service)) -> Response:
    await svc.delete(user_id, document_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
