"""Application settings, read from environment variables or a local .env file."""

from enum import StrEnum
from pathlib import Path
from zoneinfo import ZoneInfo

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class EmbeddingProvider(StrEnum):
    FASTEMBED = "fastembed"
    OPENAI = "openai"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_ignore_empty=True, extra="ignore")

    database_url: str = "sqlite+aiosqlite:///./data/app.db"

    qdrant_url: str | None = None
    qdrant_api_key: SecretStr | None = None
    qdrant_path: Path = Path("./data/qdrant")
    qdrant_collection_prefix: str = "documents"

    embedding_provider: EmbeddingProvider = EmbeddingProvider.FASTEMBED
    fastembed_model: str = "BAAI/bge-small-en-v1.5"
    fastembed_cache_dir: Path = Path("./data/models")
    openai_api_key: SecretStr | None = None
    openai_embedding_model: str = "text-embedding-3-small"
    openai_embedding_dimension: int = Field(default=1536, gt=0)

    llm_api_key: SecretStr | None = None
    llm_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai/"
    llm_model: str = "gemini-3.8-flash"

    redis_url: str = "redis://localhost:6379/0"
    chat_max_messages: int = Field(default=20, ge=2)
    chat_ttl_seconds: int = Field(default=7 * 24 * 60 * 60, gt=0)
    retrieval_limit: int = Field(default=5, gt=0, le=50)
    booking_timezone: ZoneInfo = ZoneInfo("Asia/Kathmandu")

    max_upload_bytes: int = Field(default=20 * 1024 * 1024, gt=0)
