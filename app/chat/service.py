"""Conversation workflow: understand the message, then answer it or continue a booking."""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from uuid import UUID
from zoneinfo import ZoneInfo

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.booking import (
    BookingDetails,
    BookingDraft,
    ask_for_confirmation,
    ask_for_missing,
    update_draft,
)
from app.chat.memory import ChatMemory
from app.chat.prompts import (
    Interpretation,
    answer_prompt,
    conversation_prompt,
    interpretation_prompt,
)
from app.chat.retrieval import Retriever
from app.db.bookings import BookingRepository
from app.db.models import InterviewBooking
from app.llm.base import ChatMessage, ChatModel
from app.vectorstore.base import SearchHit

# Some models cite passages in their own style, such as 【1†L1-L4】.
_MODEL_CITATION = re.compile(r"\s*【(\d+)[^】]*】")

_NOTHING_FOUND = "I couldn't find anything about that in the uploaded documents."
_DRAFT_CANCELLED = "Okay, I've stopped. No booking was saved."
_NOTHING_TO_CANCEL = (
    "There is no unfinished booking to cancel. I can't change or cancel bookings that are "
    "already saved."
)


@dataclass(frozen=True, slots=True)
class ChatTurn:
    answer: str
    draft: BookingDraft | None
    """The booking still in progress after this turn."""

    sources: Sequence[SearchHit] = ()
    booking: InterviewBooking | None = None
    """The booking saved in this turn."""


class ChatService:
    def __init__(
        self,
        chat_model: ChatModel,
        memory: ChatMemory,
        retriever: Retriever,
        session_factory: async_sessionmaker[AsyncSession],
        timezone: ZoneInfo,
    ) -> None:
        self._chat_model = chat_model
        self._memory = memory
        self._retriever = retriever
        self._session_factory = session_factory
        self._timezone = timezone

    async def send(
        self, session_id: UUID, message: str, document_ids: Sequence[UUID] | None = None
    ) -> ChatTurn:
        async with self._memory.turn(session_id):
            history = await self._memory.messages(session_id)
            draft = await self._memory.draft(session_id)
            now = datetime.now(self._timezone)
            understood = await self._chat_model.extract(
                interpretation_prompt(history, message, draft, now), Interpretation
            )
            if understood.intent == "book_interview" or (draft and understood.decision != "none"):
                turn = await self._continue_booking(session_id, understood, draft, now)
            elif understood.intent == "search_documents":
                turn = await self._answer(history, message, understood, draft, document_ids)
            else:
                answer = await self._chat_model.reply(conversation_prompt(history, message))
                turn = ChatTurn(answer, draft)
            await self._memory.save_turn(session_id, message, turn.answer, turn.draft)
            return turn

    async def _answer(
        self,
        history: Sequence[ChatMessage],
        message: str,
        understood: Interpretation,
        draft: BookingDraft | None,
        document_ids: Sequence[UUID] | None,
    ) -> ChatTurn:
        passages = await self._retriever.retrieve(understood.search_query or message, document_ids)
        if not passages:
            return ChatTurn(_NOTHING_FOUND, draft)
        answer = await self._chat_model.reply(answer_prompt(history, message, passages))
        return ChatTurn(_MODEL_CITATION.sub(r" [\1]", answer), draft, sources=passages)

    async def _continue_booking(
        self,
        session_id: UUID,
        understood: Interpretation,
        draft: BookingDraft | None,
        now: datetime,
    ) -> ChatTurn:
        if understood.decision == "cancel":
            return ChatTurn(_DRAFT_CANCELLED if draft else _NOTHING_TO_CANCEL, None)

        current = draft or BookingDraft()
        details = BookingDetails.model_validate(understood.model_dump())
        updated, problems = update_draft(current, details, now)

        # Save only what the user has seen in full and then agreed to.
        if (
            current.awaiting_confirmation
            and understood.decision == "confirm"
            and updated == current
            and not problems
        ):
            booking = await self._save(session_id, current)
            answer = (
                f"Your interview is booked for {booking.interview_date:%A %d %B %Y} "
                f"at {booking.interview_time:%H:%M}."
            )
            return ChatTurn(answer, None, booking=booking)

        updated.awaiting_confirmation = not updated.missing()
        request = ask_for_missing(updated) if updated.missing() else ask_for_confirmation(updated)
        return ChatTurn(" ".join([*problems, request]), updated)

    async def _save(self, session_id: UUID, draft: BookingDraft) -> InterviewBooking:
        async with self._session_factory.begin() as session:
            return await BookingRepository(session).save(
                InterviewBooking(
                    id=draft.id,
                    session_id=session_id,
                    name=draft.name,
                    email=draft.email,
                    interview_date=draft.interview_date,
                    interview_time=draft.interview_time,
                    timezone=self._timezone.key,
                )
            )
