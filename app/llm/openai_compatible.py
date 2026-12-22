"""LLM access through the OpenAI chat API, which Gemini, OpenAI and Ollama all offer."""

from collections.abc import Sequence

from openai import AsyncOpenAI, OpenAIError
from openai.types.chat import ChatCompletionMessageParam
from pydantic import BaseModel, ValidationError

from app.core.errors import ChatModelError
from app.llm.base import ChatMessage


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
            raise ChatModelError("The LLM request failed.") from error
        content = completion.choices[0].message.content if completion.choices else None
        if not content:
            raise ChatModelError("The LLM returned an empty answer.")
        return content.strip()

    async def extract[T: BaseModel](self, messages: Sequence[ChatMessage], schema: type[T]) -> T:
        try:
            completion = await self._client.chat.completions.parse(
                model=self._model_name, messages=_to_params(messages), response_format=schema
            )
        except (OpenAIError, ValidationError) as error:
            raise ChatModelError("The LLM request failed.") from error
        parsed = completion.choices[0].message.parsed if completion.choices else None
        if parsed is None:
            raise ChatModelError("The LLM returned an empty answer.")
        return parsed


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
