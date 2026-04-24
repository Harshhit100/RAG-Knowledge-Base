"""
Application configuration using Pydantic Settings.
Supports environment variables and .env file loading.
"""
from functools import lru_cache
from typing import Literal

from pydantic import Field, PostgresDsn, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    app_name: str = "RAG Knowledge Base"
    app_env: Literal["development", "staging", "production"] = "development"
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    app_secret_key: str = "change-me-in-production-must-be-32-chars-min"
    debug: bool = False
    log_level: str = "INFO"

    # Database
    database_url: str = "postgresql://rag_user:rag_password@localhost:5432/rag_kb"
    db_pool_size: int = 10
    db_max_overflow: int = 20
    db_pool_timeout: int = 30

    # LLM
    llm_provider: Literal["openai", "anthropic"] = "openai"
    openai_api_key: str = ""
    openai_llm_model: str = "gpt-4o"
    openai_embedding_model: str = "text-embedding-3-small"
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-3-5-sonnet-20241022"

    # Embedding
    embedding_model: str = "text-embedding-3-small"
    embedding_dimension: int = 1536

    # Chunking
    chunk_size: int = 1000
    chunk_overlap: int = 200
    chunk_strategy: Literal["recursive", "sentence", "semantic"] = "recursive"

    # Retrieval
    top_k_results: int = 5
    similarity_threshold: float = 0.70
    rerank_enabled: bool = False

    # RAG Synthesis
    max_context_tokens: int = 8000
    answer_max_tokens: int = 2000
    temperature: float = 0.1
    enable_streaming: bool = True

    # File Upload
    max_file_size_mb: int = 50
    allowed_extensions: str = "pdf,md,txt,docx"
    upload_dir: str = "./uploads"

    # Rate Limiting
    rate_limit_requests: int = 100
    rate_limit_window_seconds: int = 60

    @property
    def allowed_extensions_list(self) -> list[str]:
        return [ext.strip().lower() for ext in self.allowed_extensions.split(",")]

    @property
    def max_file_size_bytes(self) -> int:
        return self.max_file_size_mb * 1024 * 1024

    @property
    def is_production(self) -> bool:
        return self.app_env == "production"

    @field_validator("similarity_threshold")
    @classmethod
    def validate_threshold(cls, v: float) -> float:
        if not 0.0 <= v <= 1.0:
            raise ValueError("similarity_threshold must be between 0.0 and 1.0")
        return v


@lru_cache
def get_settings() -> Settings:
    """Cached settings singleton — safe for DI injection."""
    return Settings()
