"""Application settings, read from environment variables or a local .env file."""

from enum import StrEnum
from pathlib import Path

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

    max_upload_bytes: int = Field(default=20 * 1024 * 1024, gt=0)
