"""Embeddings from the OpenAI API."""

from collections.abc import Sequence
from itertools import batched

from openai import AsyncOpenAI, OpenAIError

from app.core.errors import EmbeddingError

_BATCH_SIZE = 128


class OpenAIEmbedder:
    def __init__(self, client: AsyncOpenAI, model_name: str, dimension: int) -> None:
        self._client = client
        self._model_name = model_name
        self._dimension = dimension

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for batch in batched(texts, _BATCH_SIZE):
            try:
                response = await self._client.embeddings.create(
                    model=self._model_name, input=list(batch), dimensions=self._dimension
                )
            except OpenAIError as error:
                raise EmbeddingError("The OpenAI embedding request failed.") from error
            vectors.extend(item.embedding for item in response.data)
        return vectors

    async def embed_query(self, text: str) -> list[float]:
        return (await self.embed_documents([text]))[0]
