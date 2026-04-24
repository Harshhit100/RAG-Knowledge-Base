"""
Pydantic v2 schemas for API request/response validation.
"""
from datetime import datetime
from typing import Any, Optional
from uuid import UUID

from pydantic import BaseModel, Field, field_validator


# ─── Collection Schemas ────────────────────────────────────────────────────

class CollectionCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=255, description="Unique collection name")
    description: Optional[str] = Field(None, max_length=1000)
    metadata: dict[str, Any] = Field(default_factory=dict)


class CollectionUpdate(BaseModel):
    name: Optional[str] = Field(None, min_length=1, max_length=255)
    description: Optional[str] = None
    metadata: Optional[dict[str, Any]] = None


class CollectionResponse(BaseModel):
    id: str
    name: str
    description: Optional[str]
    metadata: Optional[dict[str, Any]]
    document_count: int = 0
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}


# ─── Document Schemas ──────────────────────────────────────────────────────

class DocumentResponse(BaseModel):
    id: str
    collection_id: Optional[str]
    filename: str
    original_filename: str
    file_type: str
    file_size_bytes: int
    title: Optional[str]
    description: Optional[str]
    status: str
    error_message: Optional[str]
    chunk_count: int
    token_count: int
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}


class DocumentListResponse(BaseModel):
    documents: list[DocumentResponse]
    total: int
    page: int
    page_size: int


# ─── Chunk Schemas ─────────────────────────────────────────────────────────

class ChunkResponse(BaseModel):
    id: str
    document_id: str
    chunk_index: int
    content: str
    token_count: int
    page_number: Optional[int]
    section_title: Optional[str]

    model_config = {"from_attributes": True}


# ─── Search / RAG Schemas ──────────────────────────────────────────────────

class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000, description="Natural language query")
    collection_id: Optional[str] = Field(None, description="Scope search to a specific collection")
    top_k: int = Field(5, ge=1, le=20, description="Number of chunks to retrieve")
    similarity_threshold: float = Field(0.70, ge=0.0, le=1.0)
    include_metadata: bool = Field(True)
    search_mode: str = Field("hybrid", description="semantic | fulltext | hybrid")

    @field_validator("search_mode")
    @classmethod
    def validate_mode(cls, v: str) -> str:
        allowed = {"semantic", "fulltext", "hybrid"}
        if v not in allowed:
            raise ValueError(f"search_mode must be one of {allowed}")
        return v


class SourceCitation(BaseModel):
    chunk_id: str
    document_id: str
    document_title: str
    original_filename: str
    page_number: Optional[int]
    section_title: Optional[str]
    content_snippet: str  # First ~200 chars of the chunk
    similarity_score: float
    collection_name: Optional[str]


class SearchResult(BaseModel):
    """Raw semantic search result (no LLM synthesis)."""
    chunks: list[SourceCitation]
    query: str
    total_found: int
    search_mode: str
    latency_ms: int


class RAGRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    collection_id: Optional[str] = None
    top_k: int = Field(5, ge=1, le=20)
    similarity_threshold: float = Field(0.70, ge=0.0, le=1.0)
    search_mode: str = Field("hybrid")
    stream: bool = Field(False, description="Enable streaming response")
    conversation_history: list[dict[str, str]] = Field(
        default_factory=list,
        description="Previous turns [{role: user|assistant, content: ...}]",
    )

    @field_validator("search_mode")
    @classmethod
    def validate_mode(cls, v: str) -> str:
        allowed = {"semantic", "fulltext", "hybrid"}
        if v not in allowed:
            raise ValueError(f"search_mode must be one of {allowed}")
        return v


class RAGResponse(BaseModel):
    query: str
    answer: str
    sources: list[SourceCitation]
    model_used: str
    token_usage: dict[str, int]
    latency_ms: int
    search_mode: str
    confidence: Optional[float] = None


# ─── Feedback Schema ───────────────────────────────────────────────────────

class FeedbackRequest(BaseModel):
    search_id: str
    score: int = Field(..., ge=1, le=5, description="1=very bad, 5=excellent")
    comment: Optional[str] = Field(None, max_length=1000)


# ─── Health Schema ─────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str
    version: str
    database: str
    llm_provider: str
    embedding_model: str
