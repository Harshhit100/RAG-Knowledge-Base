"""
Search service — orchestrates retrieval and RAG synthesis.
"""
import time
from typing import AsyncGenerator, Optional

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.logging import get_logger
from app.models.models import SearchHistory
from app.schemas.schemas import RAGResponse, SearchResult, SourceCitation
from app.services.embedding_service import get_embedding_service
from app.services.rag_pipeline import RAGPipeline
from app.services.vector_store import VectorStore

logger = get_logger(__name__)
settings = get_settings()


class SearchService:

    def __init__(self, db: AsyncSession):
        self.db = db
        self.embedder = get_embedding_service()
        self.vector_store = VectorStore(db)
        self.rag_pipeline = RAGPipeline()

    async def semantic_search(
        self,
        query: str,
        collection_id: Optional[str] = None,
        top_k: int = 5,
        similarity_threshold: float = 0.70,
        mode: str = "hybrid",
    ) -> SearchResult:
        """Pure retrieval — no LLM synthesis."""
        start = time.monotonic()
        query_embedding = await self.embedder.embed_text(query)

        retrieved = await self.vector_store.search(
            query_embedding=query_embedding,
            query_text=query,
            top_k=top_k,
            similarity_threshold=similarity_threshold,
            collection_id=collection_id,
            mode=mode,
        )

        citations = VectorStore.to_citations(retrieved)
        elapsed_ms = int((time.monotonic() - start) * 1000)

        return SearchResult(
            chunks=citations,
            query=query,
            total_found=len(citations),
            search_mode=mode,
            latency_ms=elapsed_ms,
        )

    async def rag_query(
        self,
        query: str,
        collection_id: Optional[str] = None,
        top_k: int = 5,
        similarity_threshold: float = 0.70,
        mode: str = "hybrid",
        conversation_history: list[dict] | None = None,
    ) -> RAGResponse:
        """Full RAG: retrieve + synthesize + cite."""
        start = time.monotonic()

        # 1. Embed query
        query_embedding = await self.embedder.embed_text(query)

        # 2. Retrieve chunks
        retrieved = await self.vector_store.search(
            query_embedding=query_embedding,
            query_text=query,
            top_k=top_k,
            similarity_threshold=similarity_threshold,
            collection_id=collection_id,
            mode=mode,
        )

        # 3. Synthesize with LLM
        answer, token_usage, model_name = await self.rag_pipeline.run(
            query, retrieved, conversation_history
        )

        # 4. Build citations
        citations = VectorStore.to_citations(retrieved)

        elapsed_ms = int((time.monotonic() - start) * 1000)

        # 5. Persist to search history
        history = SearchHistory(
            query=query,
            answer=answer,
            collection_id=collection_id,
            retrieved_chunk_ids=[r.chunk.id for r in retrieved],
            llm_model=model_name,
            latency_ms=elapsed_ms,
            token_usage=token_usage,
        )
        self.db.add(history)
        # Note: session committed by FastAPI dependency

        logger.info(
            "RAG query complete",
            query_snippet=query[:80],
            sources=len(citations),
            model=model_name,
            latency_ms=elapsed_ms,
        )

        return RAGResponse(
            query=query,
            answer=answer,
            sources=citations,
            model_used=model_name,
            token_usage=token_usage,
            latency_ms=elapsed_ms,
            search_mode=mode,
        )

    async def rag_stream(
        self,
        query: str,
        collection_id: Optional[str] = None,
        top_k: int = 5,
        similarity_threshold: float = 0.70,
        mode: str = "hybrid",
        conversation_history: list[dict] | None = None,
    ) -> AsyncGenerator[str, None]:
        """Streaming RAG — yields SSE-ready tokens."""
        query_embedding = await self.embedder.embed_text(query)
        retrieved = await self.vector_store.search(
            query_embedding=query_embedding,
            query_text=query,
            top_k=top_k,
            similarity_threshold=similarity_threshold,
            collection_id=collection_id,
            mode=mode,
        )

        # Yield sources metadata first as a special SSE event
        citations = VectorStore.to_citations(retrieved)
        import json
        yield f"data: {json.dumps({'type': 'sources', 'sources': [c.model_dump() for c in citations]})}\n\n"

        # Then stream the answer
        async for token in self.rag_pipeline.run_stream(query, retrieved, conversation_history):
            yield f"data: {json.dumps({'type': 'token', 'content': token})}\n\n"

        yield f"data: {json.dumps({'type': 'done'})}\n\n"
