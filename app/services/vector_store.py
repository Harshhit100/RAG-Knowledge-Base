"""
Vector store operations on pgvector.
Supports semantic (cosine ANN), full-text, and hybrid search.
"""
import time
from dataclasses import dataclass
from typing import Optional

from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.exceptions import SearchError
from app.core.logging import get_logger
from app.models.models import Document, DocumentChunk
from app.schemas.schemas import SourceCitation

logger = get_logger(__name__)
settings = get_settings()


@dataclass
class RetrievedChunk:
    chunk: DocumentChunk
    document: Document
    similarity_score: float
    collection_name: Optional[str] = None


class VectorStore:
    """
    Wraps pgvector operations.
    Hybrid search combines:
      - Semantic: cosine similarity via HNSW index
      - Full-text: PostgreSQL tsvector GIN index
      - RRF (Reciprocal Rank Fusion) to merge both lists
    """

    def __init__(self, session: AsyncSession):
        self.session = session

    # ─── Upsert ────────────────────────────────────────────────────────────

    async def upsert_chunk(
        self,
        chunk: DocumentChunk,
        embedding: list[float],
    ) -> None:
        """Set the embedding on a chunk and flush."""
        chunk.embedding = embedding
        self.session.add(chunk)

    # ─── Search ────────────────────────────────────────────────────────────

    async def search(
        self,
        query_embedding: list[float],
        query_text: str,
        top_k: int = 5,
        similarity_threshold: float = 0.70,
        collection_id: Optional[str] = None,
        mode: str = "hybrid",
    ) -> list[RetrievedChunk]:
        start = time.monotonic()
        if mode == "semantic":
            results = await self._semantic_search(
                query_embedding, top_k, similarity_threshold, collection_id
            )
        elif mode == "fulltext":
            results = await self._fulltext_search(query_text, top_k, collection_id)
        else:  # hybrid
            results = await self._hybrid_search(
                query_embedding, query_text, top_k, similarity_threshold, collection_id
            )

        elapsed_ms = int((time.monotonic() - start) * 1000)
        logger.info(
            "Vector search completed",
            mode=mode,
            results=len(results),
            latency_ms=elapsed_ms,
        )
        return results

    async def _semantic_search(
        self,
        query_embedding: list[float],
        top_k: int,
        threshold: float,
        collection_id: Optional[str],
    ) -> list[RetrievedChunk]:
        """Cosine ANN search via pgvector <=> operator."""
        collection_filter = ""
        params: dict = {
            "embedding": str(query_embedding),
            "top_k": top_k,
            "threshold": 1 - threshold,  # pgvector distance, not similarity
        }
        if collection_id:
            collection_filter = "AND d.collection_id = :collection_id"
            params["collection_id"] = collection_id

        sql = text(f"""
            SELECT
                dc.id            AS chunk_id,
                dc.document_id,
                dc.chunk_index,
                dc.content,
                dc.token_count,
                dc.page_number,
                dc.section_title,
                dc.chunk_metadata,
                d.original_filename,
                d.title          AS doc_title,
                d.collection_id,
                c.name           AS collection_name,
                1 - (dc.embedding <=> :embedding::vector) AS similarity
            FROM document_chunks dc
            JOIN documents d ON d.id = dc.document_id
            LEFT JOIN collections c ON c.id = d.collection_id
            WHERE dc.embedding IS NOT NULL
              AND d.status = 'indexed'
              AND (1 - (dc.embedding <=> :embedding::vector)) >= (1 - :threshold)
              {collection_filter}
            ORDER BY dc.embedding <=> :embedding::vector
            LIMIT :top_k
        """)

        result = await self.session.execute(sql, params)
        return self._rows_to_retrieved(result.fetchall())

    async def _fulltext_search(
        self,
        query_text: str,
        top_k: int,
        collection_id: Optional[str],
    ) -> list[RetrievedChunk]:
        """PostgreSQL full-text search with ts_rank."""
        collection_filter = ""
        params: dict = {"query": query_text, "top_k": top_k}
        if collection_id:
            collection_filter = "AND d.collection_id = :collection_id"
            params["collection_id"] = collection_id

        sql = text(f"""
            SELECT
                dc.id            AS chunk_id,
                dc.document_id,
                dc.chunk_index,
                dc.content,
                dc.token_count,
                dc.page_number,
                dc.section_title,
                dc.chunk_metadata,
                d.original_filename,
                d.title          AS doc_title,
                d.collection_id,
                c.name           AS collection_name,
                ts_rank(to_tsvector('english', dc.content),
                        plainto_tsquery('english', :query)) AS similarity
            FROM document_chunks dc
            JOIN documents d ON d.id = dc.document_id
            LEFT JOIN collections c ON c.id = d.collection_id
            WHERE d.status = 'indexed'
              AND to_tsvector('english', dc.content)
                  @@ plainto_tsquery('english', :query)
              {collection_filter}
            ORDER BY similarity DESC
            LIMIT :top_k
        """)

        result = await self.session.execute(sql, params)
        return self._rows_to_retrieved(result.fetchall())

    async def _hybrid_search(
        self,
        query_embedding: list[float],
        query_text: str,
        top_k: int,
        threshold: float,
        collection_id: Optional[str],
    ) -> list[RetrievedChunk]:
        """
        Reciprocal Rank Fusion (RRF) hybrid search.
        Merges semantic and full-text rankings.
        RRF score = 1/(k + rank_semantic) + 1/(k + rank_fulltext)
        """
        collection_filter = ""
        params: dict = {
            "embedding": str(query_embedding),
            "query": query_text,
            "top_k": top_k,
            "threshold": 1 - threshold,
            "rrf_k": 60,  # RRF constant
            "fetch_k": top_k * 3,  # Retrieve more candidates before merging
        }
        if collection_id:
            collection_filter = "AND d.collection_id = :collection_id"
            params["collection_id"] = collection_id

        sql = text(f"""
            WITH semantic AS (
                SELECT
                    dc.id AS chunk_id,
                    ROW_NUMBER() OVER (ORDER BY dc.embedding <=> :embedding::vector) AS rank,
                    1 - (dc.embedding <=> :embedding::vector) AS semantic_score
                FROM document_chunks dc
                JOIN documents d ON d.id = dc.document_id
                WHERE dc.embedding IS NOT NULL
                  AND d.status = 'indexed'
                  AND (1 - (dc.embedding <=> :embedding::vector)) >= (1 - :threshold)
                  {collection_filter}
                LIMIT :fetch_k
            ),
            fulltext AS (
                SELECT
                    dc.id AS chunk_id,
                    ROW_NUMBER() OVER (
                        ORDER BY ts_rank(to_tsvector('english', dc.content),
                                         plainto_tsquery('english', :query)) DESC
                    ) AS rank,
                    ts_rank(to_tsvector('english', dc.content),
                            plainto_tsquery('english', :query)) AS ft_score
                FROM document_chunks dc
                JOIN documents d ON d.id = dc.document_id
                WHERE d.status = 'indexed'
                  AND to_tsvector('english', dc.content)
                      @@ plainto_tsquery('english', :query)
                  {collection_filter}
                LIMIT :fetch_k
            ),
            fused AS (
                SELECT
                    COALESCE(s.chunk_id, f.chunk_id) AS chunk_id,
                    COALESCE(1.0 / (:rrf_k + s.rank), 0)
                    + COALESCE(1.0 / (:rrf_k + f.rank), 0) AS rrf_score,
                    COALESCE(s.semantic_score, 0)           AS semantic_score
                FROM semantic s
                FULL OUTER JOIN fulltext f ON s.chunk_id = f.chunk_id
            )
            SELECT
                dc.id            AS chunk_id,
                dc.document_id,
                dc.chunk_index,
                dc.content,
                dc.token_count,
                dc.page_number,
                dc.section_title,
                dc.chunk_metadata,
                d.original_filename,
                d.title          AS doc_title,
                d.collection_id,
                c.name           AS collection_name,
                fused.rrf_score  AS similarity
            FROM fused
            JOIN document_chunks dc ON dc.id = fused.chunk_id
            JOIN documents d ON d.id = dc.document_id
            LEFT JOIN collections c ON c.id = d.collection_id
            ORDER BY fused.rrf_score DESC
            LIMIT :top_k
        """)

        result = await self.session.execute(sql, params)
        return self._rows_to_retrieved(result.fetchall())

    def _rows_to_retrieved(self, rows) -> list[RetrievedChunk]:
        retrieved = []
        for row in rows:
            # Build lightweight proxy objects
            chunk = DocumentChunk()
            chunk.id = row.chunk_id
            chunk.document_id = row.document_id
            chunk.chunk_index = row.chunk_index
            chunk.content = row.content
            chunk.token_count = row.token_count
            chunk.page_number = row.page_number
            chunk.section_title = row.section_title

            doc = Document()
            doc.id = row.document_id
            doc.original_filename = row.original_filename
            doc.title = row.doc_title
            doc.collection_id = row.collection_id

            retrieved.append(
                RetrievedChunk(
                    chunk=chunk,
                    document=doc,
                    similarity_score=float(row.similarity or 0),
                    collection_name=row.collection_name,
                )
            )
        return retrieved

    # ─── Conversion helper ─────────────────────────────────────────────────

    @staticmethod
    def to_citations(retrieved: list[RetrievedChunk]) -> list[SourceCitation]:
        return [
            SourceCitation(
                chunk_id=r.chunk.id,
                document_id=r.document.id,
                document_title=r.document.title or r.document.original_filename,
                original_filename=r.document.original_filename,
                page_number=r.chunk.page_number,
                section_title=r.chunk.section_title,
                content_snippet=r.chunk.content[:250].strip() + "…"
                if len(r.chunk.content) > 250
                else r.chunk.content,
                similarity_score=round(r.similarity_score, 4),
                collection_name=r.collection_name,
            )
            for r in retrieved
        ]
