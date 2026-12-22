"""LLM access through the OpenAI chat API, which Groq, OpenAI, Gemini and Ollama all offer."""

import logging
from collections.abc import Sequence

from openai import APIStatusError, AsyncOpenAI, OpenAIError
from openai.types.chat import ChatCompletionMessageParam
from pydantic import BaseModel, ValidationError

from app.core.errors import ChatModelError
from app.llm.base import ChatMessage

logger = logging.getLogger(__name__)


class OpenAICompatibleChatModel:
    def __init__(self, client: AsyncOpenAI, model_name: str) -> None:
        self._client = client
        self._model_name = model_name

    async def reply(self, messages: Sequence[ChatMessage]) -> str:
        try:
            completion = await self._client.chat.completions.create(
                model=self._model_name, messages=_to_params(messages)
            )
        except OpenAIError as error:
            raise _to_chat_model_error(error) from error
        content = completion.choices[0].message.content if completion.choices else None
        if not content:
            raise ChatModelError("The LLM returned an empty answer.")
        return content.strip()

    async def extract[T: BaseModel](self, messages: Sequence[ChatMessage], schema: type[T]) -> T:
        try:
            completion = await self._client.chat.completions.parse(
                model=self._model_name, messages=_to_params(messages), response_format=schema
            )
        except OpenAIError as error:
            raise _to_chat_model_error(error) from error
        except ValidationError as error:
            raise ChatModelError("The LLM returned an answer in the wrong format.") from error
        parsed = completion.choices[0].message.parsed if completion.choices else None
        if parsed is None:
            raise ChatModelError("The LLM returned an empty answer.")
        return parsed


def _to_chat_model_error(error: OpenAIError) -> ChatModelError:
    """Log the provider's explanation, and tell the caller only the status."""
    if not isinstance(error, APIStatusError):
        return ChatModelError("The LLM provider could not be reached or did not answer.")
    logger.error("LLM provider answered %s: %s", error.status_code, error.response.text)
    match error.status_code:
        case 401 | 403:
            reason = "refused access. Check LLM_API_KEY"
        case 404:
            reason = "does not know this model or address. Check LLM_MODEL and LLM_BASE_URL"
        case 429:
            reason = "reports that the usage limit is reached. Try again later"
        case _:
            reason = "returned an error"
    return ChatModelError(
        f"The LLM provider {reason} (HTTP {error.status_code}). The server log has the details."
    )


def _to_params(messages: Sequence[ChatMessage]) -> list[ChatCompletionMessageParam]:
    params: list[ChatCompletionMessageParam] = []
    for message in messages:
        match message.role:
            case "system":
                params.append({"role": "system", "content": message.content})
            case "user":
                params.append({"role": "user", "content": message.content})
            case "assistant":
                params.append({"role": "assistant", "content": message.content})
    return params
