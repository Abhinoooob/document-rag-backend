"""Qdrant vector store."""

from collections.abc import Sequence
from itertools import batched
from uuid import UUID

from qdrant_client import AsyncQdrantClient, models
from qdrant_client.common.client_exceptions import QdrantException
from qdrant_client.http.exceptions import ApiException

from app.core.errors import VectorStoreError
from app.vectorstore.base import SearchHit, VectorRecord

_BATCH_SIZE = 128
_DOCUMENT_ID = "document_id"
_QDRANT_ERRORS = (ApiException, QdrantException)


class QdrantVectorStore:
    def __init__(
        self,
        client: AsyncQdrantClient,
        collection: str,
        dimension: int,
        *,
        index_payload: bool = True,
    ) -> None:
        """Set `index_payload` to False for embedded Qdrant, which has no payload indexes."""
        self._client = client
        self._collection = collection
        self._dimension = dimension
        self._index_payload = index_payload

    async def prepare(self) -> None:
        if await self._client.collection_exists(self._collection):
            return
        await self._client.create_collection(
            self._collection,
            vectors_config=models.VectorParams(
                size=self._dimension, distance=models.Distance.COSINE
            ),
        )
        if self._index_payload:
            await self._client.create_payload_index(
                self._collection, _DOCUMENT_ID, field_schema=models.PayloadSchemaType.KEYWORD
            )

    async def upsert(self, records: Sequence[VectorRecord]) -> None:
        try:
            for batch in batched(records, _BATCH_SIZE):
                await self._client.upsert(
                    self._collection, points=[_to_point(record) for record in batch], wait=True
                )
        except _QDRANT_ERRORS as error:
            raise VectorStoreError("Could not store vectors in Qdrant.") from error

    async def search(
        self,
        vector: Sequence[float],
        *,
        limit: int,
        document_ids: Sequence[UUID] | None = None,
    ) -> list[SearchHit]:
        query_filter = None if document_ids is None else _document_filter(document_ids)
        try:
            response = await self._client.query_points(
                self._collection,
                query=list(vector),
                query_filter=query_filter,
                limit=limit,
                with_payload=True,
            )
        except _QDRANT_ERRORS as error:
            raise VectorStoreError("Could not search Qdrant.") from error
        return [_to_hit(point) for point in response.points]

    async def delete_document(self, document_id: UUID) -> None:
        try:
            await self._client.delete(
                self._collection,
                points_selector=models.FilterSelector(filter=_document_filter([document_id])),
                wait=True,
            )
        except _QDRANT_ERRORS as error:
            raise VectorStoreError("Could not delete vectors from Qdrant.") from error

    async def close(self) -> None:
        await self._client.close()


def _document_filter(document_ids: Sequence[UUID]) -> models.Filter:
    return models.Filter(
        must=[
            models.FieldCondition(
                key=_DOCUMENT_ID,
                match=models.MatchAny(any=[str(document_id) for document_id in document_ids]),
            )
        ]
    )


def _to_point(record: VectorRecord) -> models.PointStruct:
    return models.PointStruct(
        id=str(record.chunk_id),
        vector=record.vector,
        payload={
            _DOCUMENT_ID: str(record.document_id),
            "filename": record.filename,
            "position": record.position,
            "page_number": record.page_number,
            "text": record.text,
        },
    )


def _to_hit(point: models.ScoredPoint) -> SearchHit:
    payload = point.payload or {}
    return SearchHit(
        chunk_id=UUID(str(point.id)),
        document_id=UUID(payload[_DOCUMENT_ID]),
        filename=payload["filename"],
        position=payload["position"],
        page_number=payload["page_number"],
        text=payload["text"],
        score=point.score,
    )
