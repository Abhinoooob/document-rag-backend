"""Builds the LLM described in settings."""

from openai import AsyncOpenAI

from app.core.config import Settings
from app.llm.base import ChatModel
from app.llm.openai_compatible import OpenAICompatibleChatModel

_TIMEOUT_SECONDS = 60.0
_MAX_RETRIES = 1


def create_chat_model(settings: Settings) -> ChatModel | None:
    """Return None without an API key, so that document ingestion still works."""
    if settings.llm_api_key is None:
        return None
    client = AsyncOpenAI(
        api_key=settings.llm_api_key.get_secret_value(),
        base_url=settings.llm_base_url,
        timeout=_TIMEOUT_SECONDS,
        max_retries=_MAX_RETRIES,
    )
    return OpenAICompatibleChatModel(client, settings.llm_model)
