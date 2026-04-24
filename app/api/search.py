"""
Search API — semantic search and RAG query endpoints.
"""
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import EmbeddingError, LLMError, SearchError
from app.core.logging import get_logger
from app.db.session import get_db
from app.schemas.schemas import RAGRequest, RAGResponse, SearchRequest, SearchResult
from app.services.search_service import SearchService

router = APIRouter(prefix="/search", tags=["Search & RAG"])
logger = get_logger(__name__)


@router.post(
    "/",
    response_model=SearchResult,
    summary="Semantic / hybrid search (no LLM synthesis)",
)
async def semantic_search(
    request: SearchRequest,
    db: AsyncSession = Depends(get_db),
):
    """
    Returns relevant document chunks without LLM synthesis.
    Useful for building custom UIs or debugging retrieval quality.
    """
    svc = SearchService(db)
    try:
        return await svc.semantic_search(
            query=request.query,
            collection_id=request.collection_id,
            top_k=request.top_k,
            similarity_threshold=request.similarity_threshold,
            mode=request.search_mode,
        )
    except EmbeddingError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except SearchError as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post(
    "/ask",
    response_model=RAGResponse,
    summary="Ask a question — RAG pipeline with LLM synthesis",
)
async def rag_ask(
    request: RAGRequest,
    db: AsyncSession = Depends(get_db),
):
    """
    Full RAG pipeline:
    1. Embed query
    2. Retrieve relevant chunks (hybrid search)
    3. Synthesize answer with LLM
    4. Return answer + source citations
    """
    if request.stream:
        raise HTTPException(
            status_code=400,
            detail="Use POST /search/ask/stream for streaming responses",
        )

    svc = SearchService(db)
    try:
        return await svc.rag_query(
            query=request.query,
            collection_id=request.collection_id,
            top_k=request.top_k,
            similarity_threshold=request.similarity_threshold,
            mode=request.search_mode,
            conversation_history=request.conversation_history,
        )
    except EmbeddingError as e:
        raise HTTPException(status_code=503, detail=f"Embedding service error: {e}")
    except LLMError as e:
        raise HTTPException(status_code=503, detail=f"LLM service error: {e}")
    except Exception as e:
        logger.error("RAG query failed", error=str(e))
        raise HTTPException(status_code=500, detail="Internal server error")


@router.post(
    "/ask/stream",
    summary="Ask a question with SSE streaming response",
)
async def rag_ask_stream(
    request: RAGRequest,
    db: AsyncSession = Depends(get_db),
):
    """
    Streaming RAG via Server-Sent Events.
    Event types:
    - `sources`: JSON array of source citations (sent first)
    - `token`: LLM text token
    - `done`: stream complete
    """
    svc = SearchService(db)
    try:
        generator = svc.rag_stream(
            query=request.query,
            collection_id=request.collection_id,
            top_k=request.top_k,
            similarity_threshold=request.similarity_threshold,
            mode=request.search_mode,
            conversation_history=request.conversation_history,
        )
        return StreamingResponse(
            generator,
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )
    except Exception as e:
        logger.error("Streaming RAG failed", error=str(e))
        raise HTTPException(status_code=500, detail=str(e))
