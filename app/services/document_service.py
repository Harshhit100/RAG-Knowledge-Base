"""
Document service — business logic for document ingestion and management.
Coordinates: file storage → parsing → chunking → embedding → DB persistence.
"""
import asyncio
import os
import shutil
import time
import uuid
from pathlib import Path
from typing import Optional

import aiofiles
from fastapi import UploadFile
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.exceptions import (
    DocumentNotFoundError,
    DocumentProcessingError,
    FileTooLargeError,
    UnsupportedFileTypeError,
)
from app.core.logging import get_logger
from app.models.models import Collection, Document, DocumentChunk, DocumentStatus
from app.services.document_processor import DocumentProcessingService
from app.services.embedding_service import get_embedding_service

logger = get_logger(__name__)
settings = get_settings()

UPLOAD_DIR = Path(settings.upload_dir)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


class DocumentService:

    def __init__(self, db: AsyncSession):
        self.db = db
        self.processor = DocumentProcessingService()
        self.embedder = get_embedding_service()

    # ─── Ingest ────────────────────────────────────────────────────────────

    async def ingest_document(
        self,
        upload: UploadFile,
        collection_id: Optional[str] = None,
        title: Optional[str] = None,
        description: Optional[str] = None,
    ) -> Document:
        """
        Full ingestion pipeline:
        1. Validate file
        2. Persist to disk
        3. Create DB record (status=pending)
        4. Kick off async processing
        """
        # 1. Validate
        file_ext = self._get_extension(upload.filename or "")
        self._validate_file(upload, file_ext)

        # 2. Save to disk
        doc_id = str(uuid.uuid4())
        safe_filename = f"{doc_id}.{file_ext}"
        file_path = UPLOAD_DIR / safe_filename

        content = await upload.read()
        async with aiofiles.open(file_path, "wb") as f:
            await f.write(content)

        # 3. Create DB record
        document = Document(
            id=doc_id,
            collection_id=collection_id,
            filename=safe_filename,
            original_filename=upload.filename or safe_filename,
            file_type=file_ext,
            file_size_bytes=len(content),
            title=title,
            description=description,
            status=DocumentStatus.PENDING,
        )
        self.db.add(document)
        await self.db.flush()

        # 4. Process asynchronously
        asyncio.create_task(
            self._process_and_embed(doc_id, file_path, file_ext)
        )

        logger.info(
            "Document queued for processing",
            doc_id=doc_id,
            filename=upload.filename,
            size_bytes=len(content),
        )
        return document

    async def _process_and_embed(
        self, doc_id: str, file_path: Path, file_ext: str
    ) -> None:
        """Background task: parse → chunk → embed → persist."""
        from app.db.session import AsyncSessionLocal

        async with AsyncSessionLocal() as session:
            try:
                # Mark processing
                await session.execute(
                    update(Document)
                    .where(Document.id == doc_id)
                    .values(status=DocumentStatus.PROCESSING)
                )
                await session.commit()

                # Parse + chunk
                parsed = await self.processor.process(file_path, file_ext)

                # Embed all chunk texts in one batched call
                chunk_texts = [c.content for c in parsed.chunks]
                embeddings = await self.embedder.embed_batch(chunk_texts)

                # Persist chunks with embeddings
                db_chunks = []
                for parsed_chunk, embedding in zip(parsed.chunks, embeddings, strict=True):
                    db_chunk = DocumentChunk(
                        document_id=doc_id,
                        chunk_index=parsed_chunk.chunk_index,
                        content=parsed_chunk.content,
                        embedding=embedding,
                        token_count=parsed_chunk.token_count,
                        page_number=parsed_chunk.page_number,
                        section_title=parsed_chunk.section_title,
                        chunk_metadata=parsed_chunk.metadata,
                    )
                    db_chunks.append(db_chunk)

                session.add_all(db_chunks)

                # Update document record
                await session.execute(
                    update(Document)
                    .where(Document.id == doc_id)
                    .values(
                        status=DocumentStatus.INDEXED,
                        title=parsed.title,
                        chunk_count=len(db_chunks),
                        token_count=parsed.total_tokens,
                        doc_metadata={
                            **parsed.metadata,
                            "page_count": parsed.page_count,
                        },
                    )
                )
                await session.commit()

                logger.info(
                    "Document indexed successfully",
                    doc_id=doc_id,
                    chunks=len(db_chunks),
                    tokens=parsed.total_tokens,
                )

            except Exception as e:
                logger.error("Document processing failed", doc_id=doc_id, error=str(e))
                await session.rollback()
                await session.execute(
                    update(Document)
                    .where(Document.id == doc_id)
                    .values(status=DocumentStatus.FAILED, error_message=str(e)[:1000])
                )
                await session.commit()

    # ─── Queries ───────────────────────────────────────────────────────────

    async def get_document(self, doc_id: str) -> Document:
        result = await self.db.execute(
            select(Document).where(Document.id == doc_id)
        )
        doc = result.scalar_one_or_none()
        if not doc:
            raise DocumentNotFoundError(doc_id)
        return doc

    async def list_documents(
        self,
        collection_id: Optional[str] = None,
        page: int = 1,
        page_size: int = 20,
    ) -> tuple[list[Document], int]:
        query = select(Document)
        count_query = select(func.count(Document.id))

        if collection_id:
            query = query.where(Document.collection_id == collection_id)
            count_query = count_query.where(Document.collection_id == collection_id)

        total_result = await self.db.execute(count_query)
        total = total_result.scalar() or 0

        query = (
            query.order_by(Document.created_at.desc())
            .offset((page - 1) * page_size)
            .limit(page_size)
        )
        result = await self.db.execute(query)
        docs = result.scalars().all()
        return list(docs), total

    async def delete_document(self, doc_id: str) -> None:
        doc = await self.get_document(doc_id)
        # Remove physical file
        file_path = UPLOAD_DIR / doc.filename
        if file_path.exists():
            file_path.unlink()
        await self.db.delete(doc)
        logger.info("Document deleted", doc_id=doc_id)

    # ─── Helpers ───────────────────────────────────────────────────────────

    def _get_extension(self, filename: str) -> str:
        return Path(filename).suffix.lstrip(".").lower() if filename else ""

    def _validate_file(self, upload: UploadFile, ext: str) -> None:
        if ext not in settings.allowed_extensions_list:
            raise UnsupportedFileTypeError(ext, settings.allowed_extensions_list)
