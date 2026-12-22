"""Interface that every LLM provider implements."""

from collections.abc import Sequence
from typing import Literal, Protocol

from pydantic import BaseModel


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatModel(Protocol):
    async def reply(self, messages: Sequence[ChatMessage]) -> str:
        """Return the model's next message."""
        ...

    async def extract[T: BaseModel](self, messages: Sequence[ChatMessage], schema: type[T]) -> T:
        """Return the model's answer as an instance of `schema`."""
        ...
