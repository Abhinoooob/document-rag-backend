"""Conversation endpoints."""

from uuid import UUID, uuid4

from fastapi import APIRouter, status

from app.api.dependencies import ChatMemoryDep, ChatServiceDep
from app.api.schemas import (
    BookingResponse,
    ChatRequest,
    ChatResponse,
    ErrorResponse,
    MessageResponse,
    SourceResponse,
)

router = APIRouter(prefix="/chat", tags=["chat"])


@router.post("", responses={code: {"model": ErrorResponse} for code in (409, 502, 503)})
async def send_message(request: ChatRequest, service: ChatServiceDep) -> ChatResponse:
    """Ask about your documents or book an interview.

    Leave out `session_id` to start a conversation, then send the returned one to continue it.
    """
    session_id = request.session_id or uuid4()
    turn = await service.send(session_id, request.message, request.document_ids)
    return ChatResponse(
        session_id=session_id,
        answer=turn.answer,
        sources=[
            SourceResponse(
                number=number,
                document_id=source.document_id,
                filename=source.filename,
                page_number=source.page_number,
                text=source.text,
                score=source.score,
            )
            for number, source in enumerate(turn.sources, start=1)
        ],
        booking=None if turn.booking is None else BookingResponse.model_validate(turn.booking),
    )


@router.get("/{session_id}")
async def list_messages(session_id: UUID, memory: ChatMemoryDep) -> list[MessageResponse]:
    """Return the remembered messages, oldest first. Empty if the session is new or expired."""
    messages = await memory.messages(session_id)
    return [MessageResponse(role=message.role, content=message.content) for message in messages]


@router.delete("/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_session(session_id: UUID, memory: ChatMemoryDep) -> None:
    """Forget the conversation. Saved bookings stay."""
    await memory.clear(session_id)
