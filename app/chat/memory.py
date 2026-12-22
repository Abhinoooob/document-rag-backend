"""Chat memory in Redis: recent messages and the unfinished booking of each session."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from uuid import UUID

from redis.asyncio import Redis
from redis.exceptions import LockError

from app.chat.booking import BookingDraft
from app.core.errors import SessionBusyError
from app.llm.base import ChatMessage

# Longer than one turn can take: two LLM calls, each with one retry.
_LOCK_SECONDS = 300


class ChatMemory:
    """Everything about a session expires `ttl_seconds` after its last message."""

    def __init__(self, redis: Redis, *, max_messages: int, ttl_seconds: int) -> None:
        self._redis = redis
        self._max_messages = max_messages
        self._ttl_seconds = ttl_seconds

    @asynccontextmanager
    async def turn(self, session_id: UUID) -> AsyncIterator[None]:
        """Allow one message at a time per session, so that turns can't mix."""
        lock = self._redis.lock(f"{_key(session_id)}:lock", timeout=_LOCK_SECONDS, blocking=False)
        if not await lock.acquire():
            raise SessionBusyError("The previous message in this session is still being answered.")
        try:
            yield
        finally:
            with suppress(LockError):  # The lock may have expired by itself.
                await lock.release()

    async def messages(self, session_id: UUID) -> list[ChatMessage]:
        items = await self._redis.lrange(_messages_key(session_id), 0, -1)
        return [ChatMessage.model_validate_json(item) for item in items]

    async def draft(self, session_id: UUID) -> BookingDraft | None:
        value = await self._redis.get(_draft_key(session_id))
        return None if value is None else BookingDraft.model_validate_json(value)

    async def save_turn(
        self, session_id: UUID, question: str, answer: str, draft: BookingDraft | None
    ) -> None:
        """Add both messages and replace the draft, all or nothing."""
        messages_key, draft_key = _messages_key(session_id), _draft_key(session_id)
        async with self._redis.pipeline(transaction=True) as pipeline:
            pipeline.rpush(
                messages_key,
                ChatMessage(role="user", content=question).model_dump_json(),
                ChatMessage(role="assistant", content=answer).model_dump_json(),
            )
            pipeline.ltrim(messages_key, -self._max_messages, -1)
            pipeline.expire(messages_key, self._ttl_seconds)
            if draft is None:
                pipeline.delete(draft_key)
            else:
                pipeline.set(draft_key, draft.model_dump_json(), ex=self._ttl_seconds)
            await pipeline.execute()

    async def clear(self, session_id: UUID) -> None:
        await self._redis.delete(_messages_key(session_id), _draft_key(session_id))


def _key(session_id: UUID) -> str:
    return f"chat:{session_id}"


def _messages_key(session_id: UUID) -> str:
    return f"{_key(session_id)}:messages"


def _draft_key(session_id: UUID) -> str:
    return f"{_key(session_id)}:booking"
