"""Shared objects, created once at startup and injected into routes."""

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Annotated, cast

from fastapi import Depends, Query, Request
from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncSession

from app.chat.memory import ChatMemory
from app.chat.retrieval import Retriever
from app.chat.service import ChatService
from app.core.config import Settings
from app.core.errors import ChatNotConfiguredError
from app.db.bookings import BookingRepository
from app.db.documents import DocumentRepository
from app.db.session import Database
from app.embeddings.base import Embedder
from app.ingestion.service import IngestionService
from app.llm.base import ChatModel
from app.vectorstore.base import VectorStore

Limit = Annotated[int, Query(ge=1, le=200)]
Offset = Annotated[int, Query(ge=0)]


@dataclass(frozen=True, slots=True)
class Resources:
    settings: Settings
    database: Database
    embedder: Embedder
    vector_store: VectorStore
    redis: Redis
    chat_model: ChatModel | None


def get_resources(request: Request) -> Resources:
    return cast(Resources, request.app.state.resources)


ResourcesDep = Annotated[Resources, Depends(get_resources)]


async def get_session(resources: ResourcesDep) -> AsyncIterator[AsyncSession]:
    async with resources.database.session_factory() as session:
        yield session


SessionDep = Annotated[AsyncSession, Depends(get_session)]


def get_document_repository(session: SessionDep) -> DocumentRepository:
    return DocumentRepository(session)


def get_ingestion_service(resources: ResourcesDep) -> IngestionService:
    return IngestionService(
        resources.database.session_factory, resources.embedder, resources.vector_store
    )


def get_booking_repository(session: SessionDep) -> BookingRepository:
    return BookingRepository(session)


def get_chat_memory(resources: ResourcesDep) -> ChatMemory:
    settings = resources.settings
    return ChatMemory(
        resources.redis,
        max_messages=settings.chat_max_messages,
        ttl_seconds=settings.chat_ttl_seconds,
    )


ChatMemoryDep = Annotated[ChatMemory, Depends(get_chat_memory)]


def get_chat_service(resources: ResourcesDep, memory: ChatMemoryDep) -> ChatService:
    if resources.chat_model is None:
        raise ChatNotConfiguredError("Set LLM_API_KEY in the .env file to use the chat.")
    return ChatService(
        resources.chat_model,
        memory,
        Retriever(
            resources.embedder, resources.vector_store, limit=resources.settings.retrieval_limit
        ),
        resources.database.session_factory,
        resources.settings.booking_timezone,
    )


BookingRepositoryDep = Annotated[BookingRepository, Depends(get_booking_repository)]
ChatServiceDep = Annotated[ChatService, Depends(get_chat_service)]
DocumentRepositoryDep = Annotated[DocumentRepository, Depends(get_document_repository)]
IngestionServiceDep = Annotated[IngestionService, Depends(get_ingestion_service)]
