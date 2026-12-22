"""Response bodies."""

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict

from app.ingestion.chunking import ChunkingStrategy
from app.ingestion.extraction import FileType


class DocumentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    filename: str
    file_type: FileType
    size_bytes: int
    page_count: int | None
    chunking_strategy: ChunkingStrategy
    chunk_size: int
    chunk_overlap: int
    chunk_count: int
    embedding_model: str
    created_at: datetime


class ChunkResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    position: int
    text: str
    start_char: int
    end_char: int
    page_number: int | None


class ErrorResponse(BaseModel):
    detail: str
