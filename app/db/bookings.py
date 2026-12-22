"""Queries for interview bookings."""

from collections.abc import Sequence
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import InterviewBooking


class BookingRepository:
    """The caller controls the transaction."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def save(self, booking: InterviewBooking) -> InterviewBooking:
        """Add the booking, or return the saved one if its id already exists."""
        existing = await self._session.get(InterviewBooking, booking.id)
        if existing is not None:
            return existing
        self._session.add(booking)
        await self._session.flush()
        return booking

    async def get(self, booking_id: UUID) -> InterviewBooking | None:
        return await self._session.get(InterviewBooking, booking_id)

    async def list(self, *, limit: int, offset: int) -> Sequence[InterviewBooking]:
        statement = (
            select(InterviewBooking)
            .order_by(
                InterviewBooking.interview_date,
                InterviewBooking.interview_time,
                InterviewBooking.id,
            )
            .limit(limit)
            .offset(offset)
        )
        return (await self._session.scalars(statement)).all()
