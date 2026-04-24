"""
RAG synthesis service.
Takes retrieved chunks and generates a grounded, cited LLM answer.
Supports OpenAI and Anthropic as backends.
"""
import time
from typing import AsyncGenerator, Optional

from app.core.config import get_settings
from app.core.exceptions import LLMError
from app.core.logging import get_logger
from app.schemas.schemas import RAGResponse, SourceCitation
from app.services.vector_store import RetrievedChunk

logger = get_logger(__name__)
settings = get_settings()

# ─── Prompts ───────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are an expert knowledge base assistant. Your role is to answer questions accurately using ONLY the provided context documents.

STRICT RULES:
1. Base your answer SOLELY on the provided context. Do not use outside knowledge.
2. If the context does not contain enough information to answer, say: "I don't have enough information in the knowledge base to answer this question." Do NOT hallucinate.
3. Cite your sources using [Source N] notation inline (e.g., "According to [Source 1], ...").
4. Be concise but complete. Use markdown formatting (headers, bullet points) when it improves clarity.
5. If the question is ambiguous, answer what is most likely intended based on context.
6. Mention the page number or section when available for precision.

Format:
- Answer the question directly.
- Use [Source N] citations inline.
- At the end, list a brief "References" section only if > 3 sources are cited.
"""

def _build_context_block(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks into a numbered context block for the LLM."""
    lines = []
    for i, r in enumerate(chunks, 1):
        doc_title = r.document.title or r.document.original_filename
        page_info = f" | Page {r.chunk.page_number}" if r.chunk.page_number else ""
        section_info = f" | Section: {r.chunk.section_title}" if r.chunk.section_title else ""
        lines.append(
            f"[Source {i}] {doc_title}{page_info}{section_info}\n"
            f"Relevance: {r.similarity_score:.2%}\n"
            f"---\n{r.chunk.content}\n"
        )
    return "\n\n".join(lines)


def _build_user_message(
    query: str,
    context: str,
    conversation_history: list[dict[str, str]],
) -> list[dict]:
    """Build the messages array for the LLM call."""
    messages = []

    # Add conversation history (last 4 turns for context window management)
    for turn in conversation_history[-4:]:
        messages.append({"role": turn["role"], "content": turn["content"]})

    # Current turn with context injection
    user_content = f"""Context Documents:
{context}

---
Question: {query}

Answer based ONLY on the context above. Cite sources with [Source N]."""

    messages.append({"role": "user", "content": user_content})
    return messages


class LLMSynthesizer:
    """
    Generates answers from retrieved chunks.
    Abstracts over OpenAI and Anthropic providers.
    """

    async def synthesize(
        self,
        query: str,
        retrieved: list[RetrievedChunk],
        conversation_history: list[dict[str, str]] | None = None,
    ) -> tuple[str, dict[str, int], str]:
        """
        Returns (answer_text, token_usage, model_name).
        """
        if not retrieved:
            return (
                "I couldn't find any relevant information in the knowledge base for your query.",
                {},
                "none",
            )

        context = _build_context_block(retrieved)
        messages = _build_user_message(query, context, conversation_history or [])

        provider = settings.llm_provider
        if provider == "openai":
            return await self._openai_complete(messages)
        elif provider == "anthropic":
            return await self._anthropic_complete(messages)
        else:
            raise LLMError(provider, f"Unknown provider '{provider}'")

    async def synthesize_stream(
        self,
        query: str,
        retrieved: list[RetrievedChunk],
        conversation_history: list[dict[str, str]] | None = None,
    ) -> AsyncGenerator[str, None]:
        """Streaming variant — yields text tokens."""
        if not retrieved:
            yield "I couldn't find any relevant information in the knowledge base."
            return

        context = _build_context_block(retrieved)
        messages = _build_user_message(query, context, conversation_history or [])

        provider = settings.llm_provider
        if provider == "openai":
            async for token in self._openai_stream(messages):
                yield token
        elif provider == "anthropic":
            async for token in self._anthropic_stream(messages):
                yield token

    # ─── OpenAI ────────────────────────────────────────────────────────────

    async def _openai_complete(
        self, messages: list[dict]
    ) -> tuple[str, dict[str, int], str]:
        try:
            from openai import AsyncOpenAI

            client = AsyncOpenAI(api_key=settings.openai_api_key)
            response = await client.chat.completions.create(
                model=settings.openai_llm_model,
                messages=[{"role": "system", "content": SYSTEM_PROMPT}, *messages],
                max_tokens=settings.answer_max_tokens,
                temperature=settings.temperature,
            )
            answer = response.choices[0].message.content or ""
            usage = {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens,
            }
            return answer, usage, settings.openai_llm_model
        except Exception as e:
            raise LLMError("openai", str(e)) from e

    async def _openai_stream(self, messages: list[dict]) -> AsyncGenerator[str, None]:
        try:
            from openai import AsyncOpenAI

            client = AsyncOpenAI(api_key=settings.openai_api_key)
            stream = await client.chat.completions.create(
                model=settings.openai_llm_model,
                messages=[{"role": "system", "content": SYSTEM_PROMPT}, *messages],
                max_tokens=settings.answer_max_tokens,
                temperature=settings.temperature,
                stream=True,
            )
            async for chunk in stream:
                delta = chunk.choices[0].delta.content
                if delta:
                    yield delta
        except Exception as e:
            raise LLMError("openai", str(e)) from e

    # ─── Anthropic ─────────────────────────────────────────────────────────

    async def _anthropic_complete(
        self, messages: list[dict]
    ) -> tuple[str, dict[str, int], str]:
        try:
            import anthropic

            client = anthropic.AsyncAnthropic(api_key=settings.anthropic_api_key)
            response = await client.messages.create(
                model=settings.anthropic_model,
                system=SYSTEM_PROMPT,
                messages=messages,
                max_tokens=settings.answer_max_tokens,
            )
            answer = response.content[0].text
            usage = {
                "prompt_tokens": response.usage.input_tokens,
                "completion_tokens": response.usage.output_tokens,
                "total_tokens": response.usage.input_tokens + response.usage.output_tokens,
            }
            return answer, usage, settings.anthropic_model
        except Exception as e:
            raise LLMError("anthropic", str(e)) from e

    async def _anthropic_stream(self, messages: list[dict]) -> AsyncGenerator[str, None]:
        try:
            import anthropic

            client = anthropic.AsyncAnthropic(api_key=settings.anthropic_api_key)
            async with client.messages.stream(
                model=settings.anthropic_model,
                system=SYSTEM_PROMPT,
                messages=messages,
                max_tokens=settings.answer_max_tokens,
            ) as stream:
                async for text in stream.text_stream:
                    yield text
        except Exception as e:
            raise LLMError("anthropic", str(e)) from e


class RAGPipeline:
    """
    Orchestrates the full RAG pipeline:
    query → embed → retrieve → synthesize → respond
    """

    def __init__(self):
        self.synthesizer = LLMSynthesizer()

    async def run(
        self,
        query: str,
        retrieved: list[RetrievedChunk],
        conversation_history: list[dict[str, str]] | None = None,
    ) -> tuple[str, dict[str, int], str]:
        start = time.monotonic()
        answer, usage, model = await self.synthesizer.synthesize(
            query, retrieved, conversation_history
        )
        elapsed_ms = int((time.monotonic() - start) * 1000)
        logger.info(
            "RAG synthesis complete",
            model=model,
            latency_ms=elapsed_ms,
            tokens=usage.get("total_tokens", 0),
            sources=len(retrieved),
        )
        return answer, usage, model

    async def run_stream(
        self,
        query: str,
        retrieved: list[RetrievedChunk],
        conversation_history: list[dict[str, str]] | None = None,
    ) -> AsyncGenerator[str, None]:
        async for token in self.synthesizer.synthesize_stream(
            query, retrieved, conversation_history
        ):
            yield token
