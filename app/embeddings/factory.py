"""Builds the embedding provider chosen in settings."""

from openai import AsyncOpenAI

from app.core.config import EmbeddingProvider, Settings
from app.embeddings.base import Embedder
from app.embeddings.fastembed_provider import FastEmbedEmbedder
from app.embeddings.openai_provider import OpenAIEmbedder


def create_embedder(settings: Settings) -> Embedder:
    match settings.embedding_provider:
        case EmbeddingProvider.FASTEMBED:
            return FastEmbedEmbedder(settings.fastembed_model, settings.fastembed_cache_dir)
        case EmbeddingProvider.OPENAI:
            if settings.openai_api_key is None:
                raise ValueError("EMBEDDING_PROVIDER=openai requires OPENAI_API_KEY.")
            return OpenAIEmbedder(
                AsyncOpenAI(api_key=settings.openai_api_key.get_secret_value()),
                settings.openai_embedding_model,
                settings.openai_embedding_dimension,
            )
