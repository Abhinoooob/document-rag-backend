"""Builds the vector store described in settings."""

import re

from qdrant_client import AsyncQdrantClient

from app.core.config import Settings
from app.embeddings.base import Embedder
from app.vectorstore.base import VectorStore
from app.vectorstore.qdrant import QdrantVectorStore


def create_vector_store(settings: Settings, embedder: Embedder) -> VectorStore:
    if settings.qdrant_url is None:
        settings.qdrant_path.mkdir(parents=True, exist_ok=True)
        client = AsyncQdrantClient(path=str(settings.qdrant_path))
    else:
        api_key = settings.qdrant_api_key
        client = AsyncQdrantClient(
            url=settings.qdrant_url,
            api_key=None if api_key is None else api_key.get_secret_value(),
        )
    return QdrantVectorStore(
        client,
        _collection_name(settings, embedder),
        embedder.dimension,
        index_payload=settings.qdrant_url is not None,
    )


def _collection_name(settings: Settings, embedder: Embedder) -> str:
    """Give each model its own collection, because vectors of two models can't be compared."""
    model = re.sub(r"[^a-z0-9]+", "-", embedder.model_name.lower()).strip("-")
    return f"{settings.qdrant_collection_prefix}-{model}-{embedder.dimension}"
