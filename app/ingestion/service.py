"""Ingestion workflow: extract, chunk, embed, then store."""

import asyncio
from dataclasses import dataclass
from uuid import UUID, uuid4

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.errors import DocumentNotFoundError
from app.db.documents import DocumentRepository
from app.db.models import Document, DocumentChunk
from app.embeddings.base import Embedder
from app.ingestion.chunking import ChunkingStrategy, Span, create_chunker
from app.ingestion.extraction import ExtractedText, FileType, detect_file_type, extract_text
from app.vectorstore.base import VectorRecord, VectorStore


@dataclass(frozen=True, slots=True)
class ChunkingOptions:
    strategy: ChunkingStrategy
    size: int
    overlap: int


class IngestionService:
    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        embedder: Embedder,
        vector_store: VectorStore,
    ) -> None:
        self._session_factory = session_factory
        self._embedder = embedder
        self._vector_store = vector_store

    async def ingest(self, filename: str, content: bytes, options: ChunkingOptions) -> Document:
        file_type = detect_file_type(filename)
        extracted, spans = await asyncio.to_thread(_extract_and_split, content, file_type, options)

        document = Document(
            id=uuid4(),
            filename=filename,
            file_type=file_type.value,
            size_bytes=len(content),
            page_count=extracted.page_count,
            chunking_strategy=options.strategy.value,
            chunk_size=options.size,
            chunk_overlap=options.overlap,
            chunk_count=len(spans),
            embedding_model=self._embedder.model_name,
        )
        chunks = [
            DocumentChunk(
                id=uuid4(),
                document_id=document.id,
                position=position,
                text=extracted.text[span.start : span.end],
                start_char=span.start,
                end_char=span.end,
                page_number=extracted.page_at(span.start),
            )
            for position, span in enumerate(spans)
        ]
        vectors = await self._embedder.embed_documents([chunk.text for chunk in chunks])
        records = [
            VectorRecord(
                chunk_id=chunk.id,
                document_id=document.id,
                filename=filename,
                position=chunk.position,
                page_number=chunk.page_number,
                text=chunk.text,
                vector=vector,
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        await self._store(document, chunks, records)
        return document

    async def delete(self, document_id: UUID) -> None:
        async with self._session_factory.begin() as session:
            repository = DocumentRepository(session)
            if await repository.get(document_id) is None:
                raise DocumentNotFoundError("Document not found.")
            # Vectors go first: if this fails, the row remains and the delete can be retried.
            await self._vector_store.delete_document(document_id)
            await repository.delete(document_id)

    async def _store(
        self, document: Document, chunks: list[DocumentChunk], records: list[VectorRecord]
    ) -> None:
        """Write to both stores, removing the vectors again if either write fails."""
        try:
            await self._vector_store.upsert(records)
            async with self._session_factory.begin() as session:
                await DocumentRepository(session).add(document, chunks)
        except Exception as error:
            try:
                await self._vector_store.delete_document(document.id)
            except Exception as cleanup_error:
                error.add_note(f"Vectors of document {document.id} remain: {cleanup_error!r}")
            raise


def _extract_and_split(
    content: bytes, file_type: FileType, options: ChunkingOptions
) -> tuple[ExtractedText, list[Span]]:
    chunker = create_chunker(options.strategy, options.size, options.overlap)
    extracted = extract_text(content, file_type)
    return extracted, chunker.split(extracted.text)
