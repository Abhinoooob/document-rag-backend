"""Shared objects, created once at startup and injected into routes."""

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Annotated, cast

from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.db.documents import DocumentRepository
from app.db.session import Database
from app.embeddings.base import Embedder
from app.ingestion.service import IngestionService
from app.vectorstore.base import VectorStore


@dataclass(frozen=True, slots=True)
class Resources:
    settings: Settings
    database: Database
    embedder: Embedder
    vector_store: VectorStore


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


DocumentRepositoryDep = Annotated[DocumentRepository, Depends(get_document_repository)]
IngestionServiceDep = Annotated[IngestionService, Depends(get_ingestion_service)]
