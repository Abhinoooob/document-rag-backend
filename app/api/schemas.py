"""Request and response bodies."""

from datetime import date, datetime, time
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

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


class ChatRequest(BaseModel):
    message: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]
    session_id: UUID | None = None
    document_ids: list[UUID] | None = Field(
        default=None, min_length=1, max_length=100, description="Search only these documents"
    )

    model_config = ConfigDict(
        json_schema_extra={"examples": [{"message": "What are my documents about?"}]}
    )


class SourceResponse(BaseModel):
    number: int = Field(description="The number used for citations in the answer")
    document_id: UUID
    filename: str
    page_number: int | None
    text: str
    score: float


class BookingResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    name: str
    email: str
    interview_date: date
    interview_time: time
    timezone: str
    created_at: datetime


class ChatResponse(BaseModel):
    session_id: UUID
    answer: str
    sources: list[SourceResponse]
    booking: BookingResponse | None = Field(description="Set when this message saved a booking")


class MessageResponse(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ErrorResponse(BaseModel):
    detail: str
