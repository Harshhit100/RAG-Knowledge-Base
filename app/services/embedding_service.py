"""
Embedding service — generates vector embeddings via OpenAI.
Handles batching, rate-limit retries, and caching.
"""
import asyncio
import hashlib
import json
from typing import Optional

from openai import AsyncOpenAI
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from app.core.config import get_settings
from app.core.exceptions import EmbeddingError
from app.core.logging import get_logger

logger = get_logger(__name__)
settings = get_settings()

# OpenAI batch limit for embedding API
_OPENAI_BATCH_SIZE = 100


class EmbeddingService:
    """
    Generates text embeddings using OpenAI's embedding API.
    Features:
    - Async batch processing (respects API batch limits)
    - Exponential back-off on rate limit errors
    - In-memory LRU cache for repeated chunks (dev-friendly)
    """

    def __init__(self):
        if not settings.openai_api_key:
            raise EmbeddingError("OPENAI_API_KEY is not configured")
        self._client = AsyncOpenAI(api_key=settings.openai_api_key)
        self._model = settings.embedding_model
        self._dimension = settings.embedding_dimension
        self._cache: dict[str, list[float]] = {}

    async def embed_text(self, text: str) -> list[float]:
        """Embed a single text string."""
        results = await self.embed_batch([text])
        return results[0]

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """
        Embed a list of texts with batching.
        Returns embeddings in the same order as input.
        """
        if not texts:
            return []

        # Check cache
        embeddings: list[Optional[list[float]]] = [None] * len(texts)
        uncached_indices: list[int] = []
        uncached_texts: list[str] = []

        for i, text in enumerate(texts):
            cache_key = hashlib.md5(f"{self._model}:{text}".encode()).hexdigest()
            if cache_key in self._cache:
                embeddings[i] = self._cache[cache_key]
            else:
                uncached_indices.append(i)
                uncached_texts.append(text)

        if uncached_texts:
            fetched = await self._embed_with_batching(uncached_texts)
            for idx, embedding in zip(uncached_indices, fetched, strict=True):
                text = texts[idx]
                cache_key = hashlib.md5(f"{self._model}:{text}".encode()).hexdigest()
                self._cache[cache_key] = embedding
                embeddings[idx] = embedding

        return [e for e in embeddings if e is not None]

    async def _embed_with_batching(self, texts: list[str]) -> list[list[float]]:
        """Split into batches and call OpenAI API."""
        all_embeddings: list[list[float]] = []
        batches = [
            texts[i : i + _OPENAI_BATCH_SIZE]
            for i in range(0, len(texts), _OPENAI_BATCH_SIZE)
        ]
        for batch_num, batch in enumerate(batches):
            logger.debug("Embedding batch", batch=batch_num + 1, total=len(batches), size=len(batch))
            batch_embeddings = await self._call_api(batch)
            all_embeddings.extend(batch_embeddings)
            if len(batches) > 1:
                await asyncio.sleep(0.1)  # Small delay between batches
        return all_embeddings

    @retry(
        retry=retry_if_exception_type(Exception),
        wait=wait_exponential(multiplier=1, min=2, max=60),
        stop=stop_after_attempt(4),
        reraise=True,
    )
    async def _call_api(self, texts: list[str]) -> list[list[float]]:
        """Single API call with retry logic."""
        try:
            response = await self._client.embeddings.create(
                model=self._model,
                input=texts,
                dimensions=self._dimension,
            )
            # API guarantees ordering by index
            return [item.embedding for item in sorted(response.data, key=lambda x: x.index)]
        except Exception as e:
            logger.warning("Embedding API error, will retry", error=str(e))
            raise EmbeddingError(str(e)) from e

    @property
    def dimension(self) -> int:
        return self._dimension


# Singleton
_embedding_service: Optional[EmbeddingService] = None


def get_embedding_service() -> EmbeddingService:
    global _embedding_service
    if _embedding_service is None:
        _embedding_service = EmbeddingService()
    return _embedding_service
