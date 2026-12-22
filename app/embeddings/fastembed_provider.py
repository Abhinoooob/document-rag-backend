"""Local embeddings with FastEmbed (ONNX, CPU). Needs no API key."""

import asyncio
from collections.abc import Sequence
from pathlib import Path
from threading import Lock

from fastembed import TextEmbedding

from app.core.errors import EmbeddingError


class FastEmbedEmbedder:
    """Downloads the model on first use, then reads it from `cache_dir`."""

    def __init__(self, model_name: str, cache_dir: Path) -> None:
        self._model_name = model_name
        self._cache_dir = cache_dir
        self._dimension = TextEmbedding.get_embedding_size(model_name)
        self._model: TextEmbedding | None = None
        self._load_lock = Lock()

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return await asyncio.to_thread(self._embed_documents, texts)

    async def embed_query(self, text: str) -> list[float]:
        return await asyncio.to_thread(self._embed_query, text)

    def _load(self) -> TextEmbedding:
        with self._load_lock:
            if self._model is None:
                try:
                    self._model = TextEmbedding(self._model_name, cache_dir=str(self._cache_dir))
                except Exception as error:
                    raise EmbeddingError(
                        f"Could not load embedding model '{self._model_name}'. "
                        "The first use downloads it from huggingface.co."
                    ) from error
            return self._model

    def _embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self._load().passage_embed(list(texts))]

    def _embed_query(self, text: str) -> list[float]:
        vector: list[float] = next(iter(self._load().query_embed(text))).tolist()
        return vector
