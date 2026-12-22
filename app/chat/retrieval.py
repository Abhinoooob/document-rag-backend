"""Finds the passages that are closest in meaning to a question."""

from collections.abc import Sequence
from uuid import UUID

from app.embeddings.base import Embedder
from app.vectorstore.base import SearchHit, VectorStore

_CANDIDATES_PER_PASSAGE = 4


class Retriever:
    def __init__(self, embedder: Embedder, vector_store: VectorStore, *, limit: int) -> None:
        self._embedder = embedder
        self._vector_store = vector_store
        self._limit = limit

    async def retrieve(
        self, question: str, document_ids: Sequence[UUID] | None = None
    ) -> list[SearchHit]:
        """Return the best passages, counting text that was uploaded twice only once."""
        vector = await self._embedder.embed_query(question)
        candidates = await self._vector_store.search(
            vector, limit=self._limit * _CANDIDATES_PER_PASSAGE, document_ids=document_ids
        )
        unique: dict[str, SearchHit] = {}
        for candidate in candidates:
            unique.setdefault(candidate.text, candidate)
        return list(unique.values())[: self._limit]
