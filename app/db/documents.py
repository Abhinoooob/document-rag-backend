"""Queries for documents and their chunks."""

from collections.abc import Sequence
from uuid import UUID

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Document, DocumentChunk


class DocumentRepository:
    """The caller controls the transaction."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def add(self, document: Document, chunks: Sequence[DocumentChunk]) -> None:
        self._session.add(document)
        await self._session.flush()
        self._session.add_all(chunks)
        await self._session.flush()

    async def get(self, document_id: UUID) -> Document | None:
        return await self._session.get(Document, document_id)

    async def list(self, *, limit: int, offset: int) -> Sequence[Document]:
        statement = (
            select(Document)
            .order_by(Document.created_at.desc(), Document.id)
            .limit(limit)
            .offset(offset)
        )
        return (await self._session.scalars(statement)).all()

    async def list_chunks(
        self, document_id: UUID, *, limit: int, offset: int
    ) -> Sequence[DocumentChunk]:
        statement = (
            select(DocumentChunk)
            .where(DocumentChunk.document_id == document_id)
            .order_by(DocumentChunk.position)
            .limit(limit)
            .offset(offset)
        )
        return (await self._session.scalars(statement)).all()

    async def delete(self, document_id: UUID) -> None:
        await self._session.execute(
            delete(DocumentChunk).where(DocumentChunk.document_id == document_id)
        )
        await self._session.execute(delete(Document).where(Document.id == document_id))
