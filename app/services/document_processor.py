"""
Document processing pipeline: parse → clean → chunk → ready for embedding.
Supports PDF, Markdown, plain text, and DOCX.
"""
import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import tiktoken
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

from app.core.config import get_settings
from app.core.exceptions import DocumentProcessingError, UnsupportedFileTypeError
from app.core.logging import get_logger

logger = get_logger(__name__)
settings = get_settings()


@dataclass
class ParsedChunk:
    content: str
    chunk_index: int
    page_number: Optional[int] = None
    section_title: Optional[str] = None
    token_count: int = 0
    metadata: dict = field(default_factory=dict)


@dataclass
class ParsedDocument:
    raw_text: str
    chunks: list[ParsedChunk]
    title: Optional[str]
    total_tokens: int
    page_count: Optional[int]
    metadata: dict = field(default_factory=dict)


class TokenCounter:
    """Token counter using tiktoken (cl100k_base for GPT-4 / Ada-002)."""

    _encoder = None

    @classmethod
    def _get_encoder(cls):
        if cls._encoder is None:
            cls._encoder = tiktoken.get_encoding("cl100k_base")
        return cls._encoder

    @classmethod
    def count(cls, text: str) -> int:
        return len(cls._get_encoder().encode(text))


class DocumentParser:
    """Parses various file formats into clean text."""

    def parse(self, file_path: Path, file_type: str) -> tuple[str, dict]:
        """Returns (raw_text, metadata)."""
        parsers = {
            "pdf": self._parse_pdf,
            "md": self._parse_markdown,
            "txt": self._parse_text,
            "docx": self._parse_docx,
        }
        parser_fn = parsers.get(file_type.lower())
        if not parser_fn:
            raise UnsupportedFileTypeError(file_type, settings.allowed_extensions_list)

        try:
            return parser_fn(file_path)
        except UnsupportedFileTypeError:
            raise
        except Exception as e:
            raise DocumentProcessingError(file_path.name, str(e)) from e

    def _parse_pdf(self, path: Path) -> tuple[str, dict]:
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        pages_text = []
        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            pages_text.append((i + 1, text))

        full_text = "\n\n".join(t for _, t in pages_text)
        meta = {
            "page_count": len(reader.pages),
            "pages": {p: t[:200] for p, t in pages_text},  # first 200 chars per page
            "pdf_info": {
                k: str(v)
                for k, v in (reader.metadata or {}).items()
                if k in ("/Title", "/Author", "/Subject")
            },
        }
        title = (reader.metadata or {}).get("/Title", None)
        if title:
            meta["extracted_title"] = title
        return full_text, meta

    def _parse_markdown(self, path: Path) -> tuple[str, dict]:
        content = path.read_text(encoding="utf-8")
        # Extract title from first H1
        title_match = re.search(r"^#\s+(.+)$", content, re.MULTILINE)
        meta = {
            "format": "markdown",
            "extracted_title": title_match.group(1).strip() if title_match else None,
        }
        return content, meta

    def _parse_text(self, path: Path) -> tuple[str, dict]:
        content = path.read_text(encoding="utf-8", errors="replace")
        return content, {"format": "text"}

    def _parse_docx(self, path: Path) -> tuple[str, dict]:
        from docx import Document

        doc = Document(str(path))
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        full_text = "\n\n".join(paragraphs)
        core = doc.core_properties
        meta = {
            "format": "docx",
            "extracted_title": getattr(core, "title", None),
            "author": getattr(core, "author", None),
        }
        return full_text, meta


class TextCleaner:
    """Cleans extracted text: removes noise while preserving structure."""

    def clean(self, text: str) -> str:
        # Normalize unicode whitespace
        text = text.replace("\xa0", " ").replace("\u200b", "")
        # Collapse 3+ newlines → 2
        text = re.sub(r"\n{3,}", "\n\n", text)
        # Collapse long runs of spaces (but not leading indentation)
        text = re.sub(r"[ \t]{3,}", "  ", text)
        # Remove null bytes
        text = text.replace("\x00", "")
        return text.strip()


class ChunkingStrategy:
    """
    Multi-strategy chunker.
    - recursive: RecursiveCharacterTextSplitter (default, works for all types)
    - markdown: Header-aware splitter for .md files
    - sentence: Sentence-boundary aware
    """

    def __init__(self):
        self.encoding = tiktoken.get_encoding("cl100k_base")

    def chunk(
        self,
        text: str,
        strategy: str,
        file_type: str,
        doc_metadata: dict,
    ) -> list[ParsedChunk]:
        if strategy == "recursive" or file_type not in ("md",):
            return self._recursive_chunk(text, doc_metadata)
        elif file_type == "md":
            return self._markdown_chunk(text, doc_metadata)
        return self._recursive_chunk(text, doc_metadata)

    def _recursive_chunk(self, text: str, doc_metadata: dict) -> list[ParsedChunk]:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            length_function=TokenCounter.count,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        raw_chunks = splitter.split_text(text)
        chunks = []
        for i, chunk_text in enumerate(raw_chunks):
            token_count = TokenCounter.count(chunk_text)
            chunks.append(
                ParsedChunk(
                    content=chunk_text,
                    chunk_index=i,
                    token_count=token_count,
                    metadata={},
                )
            )
        return chunks

    def _markdown_chunk(self, text: str, doc_metadata: dict) -> list[ParsedChunk]:
        headers_to_split = [
            ("#", "h1"),
            ("##", "h2"),
            ("###", "h3"),
        ]
        header_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=headers_to_split, strip_headers=False
        )
        header_docs = header_splitter.split_text(text)

        # Further split large sections
        recursive_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            length_function=TokenCounter.count,
        )
        chunks = []
        chunk_idx = 0
        for doc in header_docs:
            sub_chunks = recursive_splitter.split_text(doc.page_content)
            section = doc.metadata.get("h1") or doc.metadata.get("h2") or None
            for sub in sub_chunks:
                chunks.append(
                    ParsedChunk(
                        content=sub,
                        chunk_index=chunk_idx,
                        section_title=section,
                        token_count=TokenCounter.count(sub),
                        metadata=doc.metadata,
                    )
                )
                chunk_idx += 1
        return chunks


class DocumentProcessingService:
    """
    Orchestrates the full document processing pipeline:
    parse → clean → chunk → return ParsedDocument
    """

    def __init__(self):
        self.parser = DocumentParser()
        self.cleaner = TextCleaner()
        self.chunker = ChunkingStrategy()

    async def process(self, file_path: Path, file_type: str) -> ParsedDocument:
        logger.info(
            "Starting document processing",
            path=str(file_path),
            file_type=file_type,
        )

        # 1. Parse
        raw_text, doc_metadata = self.parser.parse(file_path, file_type)

        # 2. Clean
        clean_text = self.cleaner.clean(raw_text)

        if not clean_text.strip():
            raise DocumentProcessingError(
                file_path.name, "Document appears to be empty after parsing"
            )

        # 3. Chunk
        strategy = settings.chunk_strategy
        chunks = self.chunker.chunk(clean_text, strategy, file_type, doc_metadata)

        if not chunks:
            raise DocumentProcessingError(file_path.name, "No chunks produced from document")

        total_tokens = sum(c.token_count for c in chunks)
        title = doc_metadata.get("extracted_title") or file_path.stem.replace("_", " ").title()

        logger.info(
            "Document processing complete",
            chunks=len(chunks),
            total_tokens=total_tokens,
            title=title,
        )

        return ParsedDocument(
            raw_text=clean_text,
            chunks=chunks,
            title=title,
            total_tokens=total_tokens,
            page_count=doc_metadata.get("page_count"),
            metadata=doc_metadata,
        )
