"""Interface that every vector store implements."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol
from uuid import UUID


@dataclass(frozen=True, slots=True)
class VectorRecord:
    chunk_id: UUID
    document_id: UUID
    filename: str
    position: int
    page_number: int | None
    text: str
    vector: list[float]


@dataclass(frozen=True, slots=True)
class SearchHit:
    chunk_id: UUID
    document_id: UUID
    filename: str
    position: int
    page_number: int | None
    text: str
    score: float


class VectorStore(Protocol):
    async def prepare(self) -> None:
        """Create the collection if it does not exist."""
        ...

    async def upsert(self, records: Sequence[VectorRecord]) -> None: ...

    async def search(
        self,
        vector: Sequence[float],
        *,
        limit: int,
        document_ids: Sequence[UUID] | None = None,
    ) -> list[SearchHit]:
        """Return the closest chunks, best first, optionally only from `document_ids`."""
        ...

    async def delete_document(self, document_id: UUID) -> None: ...

    async def close(self) -> None: ...
