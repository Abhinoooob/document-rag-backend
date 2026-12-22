"""Interview booking endpoints. Bookings are made through the chat."""

from uuid import UUID

from fastapi import APIRouter

from app.api.dependencies import BookingRepositoryDep, Limit, Offset
from app.api.schemas import BookingResponse, ErrorResponse
from app.core.errors import BookingNotFoundError

router = APIRouter(prefix="/bookings", tags=["bookings"])


@router.get("")
async def list_bookings(
    repository: BookingRepositoryDep, limit: Limit = 50, offset: Offset = 0
) -> list[BookingResponse]:
    bookings = await repository.list(limit=limit, offset=offset)
    return [BookingResponse.model_validate(booking) for booking in bookings]


@router.get("/{booking_id}", responses={404: {"model": ErrorResponse}})
async def get_booking(booking_id: UUID, repository: BookingRepositoryDep) -> BookingResponse:
    booking = await repository.get(booking_id)
    if booking is None:
        raise BookingNotFoundError("Booking not found.")
    return BookingResponse.model_validate(booking)
