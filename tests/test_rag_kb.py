"""
Test suite for the RAG Knowledge Base.
Run: pytest tests/ -v --asyncio-mode=auto
"""
import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from httpx import AsyncClient, ASGITransport


# ─── Fixtures ─────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def event_loop():
    loop = asyncio.get_event_loop_policy().new_event_loop()
    yield loop
    loop.close()


@pytest.fixture
def sample_pdf(tmp_path: Path) -> Path:
    """Create a minimal valid PDF for testing."""
    pdf_content = b"""%PDF-1.4
1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj
2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj
3 0 obj<</Type/Page/MediaBox[0 0 612 792]/Parent 2 0 R
/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>endobj
4 0 obj<</Length 44>>stream
BT /F1 12 Tf 100 700 Td (Hello World Test Document) Tj ET
endstream
endobj
5 0 obj<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>endobj
xref
0 6
0000000000 65535 f
0000000009 00000 n
0000000058 00000 n
0000000115 00000 n
0000000274 00000 n
0000000370 00000 n
trailer<</Size 6/Root 1 0 R>>
startxref
441
%%EOF"""
    p = tmp_path / "test.pdf"
    p.write_bytes(pdf_content)
    return p


@pytest.fixture
def sample_markdown(tmp_path: Path) -> Path:
    content = """# Test Document

## Introduction
This is a test document for the RAG knowledge base system.
It covers various topics about software engineering.

## Architecture
The system uses pgvector for storing embeddings and FastAPI for the API layer.

### Components
- Document processor: Parses and chunks documents
- Embedding service: Generates vector embeddings
- Vector store: pgvector with HNSW index for ANN search
- RAG pipeline: LLM synthesis with source citations

## Conclusion
This is a comprehensive system for internal knowledge management.
"""
    p = tmp_path / "test.md"
    p.write_text(content)
    return p


# ─── Unit Tests ───────────────────────────────────────────────────────────

class TestTextCleaner:
    def test_removes_extra_newlines(self):
        from app.services.document_processor import TextCleaner
        cleaner = TextCleaner()
        result = cleaner.clean("hello\n\n\n\nworld")
        assert "\n\n\n" not in result
        assert "hello" in result
        assert "world" in result

    def test_strips_null_bytes(self):
        from app.services.document_processor import TextCleaner
        cleaner = TextCleaner()
        result = cleaner.clean("hello\x00world")
        assert "\x00" not in result

    def test_normalizes_nbsp(self):
        from app.services.document_processor import TextCleaner
        cleaner = TextCleaner()
        result = cleaner.clean("hello\xa0world")
        assert "\xa0" not in result


class TestTokenCounter:
    def test_counts_tokens(self):
        from app.services.document_processor import TokenCounter
        count = TokenCounter.count("Hello, world!")
        assert count > 0
        assert isinstance(count, int)

    def test_empty_string(self):
        from app.services.document_processor import TokenCounter
        assert TokenCounter.count("") == 0


class TestChunkingStrategy:
    def test_recursive_chunk_produces_chunks(self, sample_markdown: Path):
        from app.services.document_processor import ChunkingStrategy
        text = sample_markdown.read_text()
        chunker = ChunkingStrategy()
        chunks = chunker.chunk(text, "recursive", "md", {})
        assert len(chunks) > 0
        for c in chunks:
            assert c.content.strip()
            assert c.chunk_index >= 0

    def test_markdown_chunk_preserves_sections(self, sample_markdown: Path):
        from app.services.document_processor import ChunkingStrategy
        text = sample_markdown.read_text()
        chunker = ChunkingStrategy()
        chunks = chunker.chunk(text, "recursive", "md", {})
        all_content = " ".join(c.content for c in chunks)
        assert "pgvector" in all_content

    def test_chunk_indices_are_sequential(self, sample_markdown: Path):
        from app.services.document_processor import ChunkingStrategy
        text = sample_markdown.read_text()
        chunker = ChunkingStrategy()
        chunks = chunker.chunk(text, "recursive", "txt", {})
        indices = [c.chunk_index for c in chunks]
        assert indices == list(range(len(chunks)))


class TestDocumentParser:
    def test_parse_markdown(self, sample_markdown: Path):
        from app.services.document_processor import DocumentParser
        parser = DocumentParser()
        text, meta = parser.parse(sample_markdown, "md")
        assert "pgvector" in text
        assert meta.get("format") == "markdown"
        assert meta.get("extracted_title") == "Test Document"

    def test_parse_text(self, tmp_path: Path):
        from app.services.document_processor import DocumentParser
        p = tmp_path / "test.txt"
        p.write_text("This is a plain text document.")
        parser = DocumentParser()
        text, meta = parser.parse(p, "txt")
        assert "plain text" in text

    def test_unsupported_type_raises(self, tmp_path: Path):
        from app.core.exceptions import UnsupportedFileTypeError
        from app.services.document_processor import DocumentParser
        p = tmp_path / "test.xyz"
        p.write_text("data")
        parser = DocumentParser()
        with pytest.raises(UnsupportedFileTypeError):
            parser.parse(p, "xyz")


class TestExceptions:
    def test_document_not_found(self):
        from app.core.exceptions import DocumentNotFoundError
        e = DocumentNotFoundError("abc-123")
        assert "abc-123" in str(e)

    def test_unsupported_file_type(self):
        from app.core.exceptions import UnsupportedFileTypeError
        e = UnsupportedFileTypeError("exe", ["pdf", "md"])
        assert ".exe" in str(e)
        assert "pdf" in str(e)

    def test_embedding_error(self):
        from app.core.exceptions import EmbeddingError
        e = EmbeddingError("rate limit exceeded")
        assert "rate limit" in str(e)


class TestSchemas:
    def test_search_request_validation(self):
        from app.schemas.schemas import SearchRequest
        req = SearchRequest(query="test query", top_k=5)
        assert req.query == "test query"
        assert req.top_k == 5
        assert req.search_mode == "hybrid"

    def test_search_request_invalid_mode(self):
        from pydantic import ValidationError
        from app.schemas.schemas import SearchRequest
        with pytest.raises(ValidationError):
            SearchRequest(query="test", search_mode="invalid_mode")

    def test_rag_request_default_values(self):
        from app.schemas.schemas import RAGRequest
        req = RAGRequest(query="What is RAG?")
        assert req.top_k == 5
        assert req.similarity_threshold == 0.70
        assert req.stream is False
        assert req.conversation_history == []

    def test_collection_create(self):
        from app.schemas.schemas import CollectionCreate
        col = CollectionCreate(name="Engineering Docs")
        assert col.name == "Engineering Docs"
        assert col.metadata == {}


# ─── Integration Tests (with mocked DB & LLM) ─────────────────────────────

@pytest.fixture
def mock_db():
    session = AsyncMock()
    session.execute = AsyncMock()
    session.commit = AsyncMock()
    session.rollback = AsyncMock()
    session.close = AsyncMock()
    session.flush = AsyncMock()
    session.add = MagicMock()
    return session


@pytest.fixture
def mock_embedder():
    embedder = AsyncMock()
    embedder.embed_text = AsyncMock(return_value=[0.1] * 1536)
    embedder.embed_batch = AsyncMock(return_value=[[0.1] * 1536])
    return embedder


class TestEmbeddingServiceInit:
    def test_raises_without_api_key(self):
        from app.core.exceptions import EmbeddingError
        from app.services.embedding_service import EmbeddingService
        with patch("app.services.embedding_service.settings") as mock_settings:
            mock_settings.openai_api_key = ""
            with pytest.raises(EmbeddingError):
                EmbeddingService()


class TestDocumentProcessingService:
    @pytest.mark.asyncio
    async def test_process_markdown(self, sample_markdown: Path):
        from app.services.document_processor import DocumentProcessingService
        svc = DocumentProcessingService()
        result = await svc.process(sample_markdown, "md")
        assert result.title is not None
        assert len(result.chunks) > 0
        assert result.total_tokens > 0
        all_text = " ".join(c.content for c in result.chunks)
        assert "pgvector" in all_text

    @pytest.mark.asyncio
    async def test_process_empty_raises(self, tmp_path: Path):
        from app.core.exceptions import DocumentProcessingError
        from app.services.document_processor import DocumentProcessingService
        p = tmp_path / "empty.txt"
        p.write_text("   \n  ")
        svc = DocumentProcessingService()
        with pytest.raises(DocumentProcessingError):
            await svc.process(p, "txt")


class TestSettings:
    def test_allowed_extensions_list(self):
        from app.core.config import Settings
        s = Settings(allowed_extensions="pdf,md,txt")
        assert "pdf" in s.allowed_extensions_list
        assert "md" in s.allowed_extensions_list

    def test_threshold_validation(self):
        from pydantic import ValidationError
        from app.core.config import Settings
        with pytest.raises(ValidationError):
            Settings(similarity_threshold=1.5)

    def test_max_file_size_bytes(self):
        from app.core.config import Settings
        s = Settings(max_file_size_mb=10)
        assert s.max_file_size_bytes == 10 * 1024 * 1024
