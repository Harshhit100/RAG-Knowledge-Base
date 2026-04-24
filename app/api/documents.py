"""
Documents API — upload, list, get, delete.
"""
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import (
    DocumentNotFoundError,
    DocumentProcessingError,
    FileTooLargeError,
    UnsupportedFileTypeError,
)
from app.core.logging import get_logger
from app.db.session import get_db
from app.schemas.schemas import DocumentListResponse, DocumentResponse
from app.services.document_service import DocumentService

router = APIRouter(prefix="/documents", tags=["Documents"])
logger = get_logger(__name__)


@router.post(
    "/upload",
    response_model=DocumentResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Upload a document for indexing",
)
async def upload_document(
    file: UploadFile = File(..., description="PDF, Markdown, TXT, or DOCX file"),
    collection_id: Optional[str] = Form(None, description="Target collection UUID"),
    title: Optional[str] = Form(None, description="Override document title"),
    description: Optional[str] = Form(None),
    db: AsyncSession = Depends(get_db),
):
    """
    Upload a document. Processing (chunking + embedding) happens asynchronously.
    Poll `GET /documents/{id}` for `status: indexed` before querying.
    """
    svc = DocumentService(db)
    try:
        doc = await svc.ingest_document(
            upload=file,
            collection_id=collection_id,
            title=title,
            description=description,
        )
        return DocumentResponse.model_validate(doc)
    except UnsupportedFileTypeError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except FileTooLargeError as e:
        raise HTTPException(status_code=413, detail=str(e))
    except DocumentProcessingError as e:
        raise HTTPException(status_code=422, detail=str(e))


@router.get(
    "/",
    response_model=DocumentListResponse,
    summary="List all documents",
)
async def list_documents(
    collection_id: Optional[str] = Query(None),
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    db: AsyncSession = Depends(get_db),
):
    svc = DocumentService(db)
    docs, total = await svc.list_documents(
        collection_id=collection_id, page=page, page_size=page_size
    )
    return DocumentListResponse(
        documents=[DocumentResponse.model_validate(d) for d in docs],
        total=total,
        page=page,
        page_size=page_size,
    )


@router.get(
    "/{document_id}",
    response_model=DocumentResponse,
    summary="Get document details and processing status",
)
async def get_document(
    document_id: str,
    db: AsyncSession = Depends(get_db),
):
    svc = DocumentService(db)
    try:
        doc = await svc.get_document(document_id)
        return DocumentResponse.model_validate(doc)
    except DocumentNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.delete(
    "/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a document and all its chunks",
)
async def delete_document(
    document_id: str,
    db: AsyncSession = Depends(get_db),
):
    svc = DocumentService(db)
    try:
        await svc.delete_document(document_id)
    except DocumentNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
