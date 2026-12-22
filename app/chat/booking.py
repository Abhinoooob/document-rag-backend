"""Rules for collecting an interview booking over several messages.

The LLM only reads values out of the conversation. This module checks them and
decides what happens next, so a booking is never saved on the LLM's word alone.
"""

from datetime import date, datetime, time
from uuid import UUID, uuid4

from pydantic import BaseModel, EmailStr, Field, TypeAdapter, ValidationError

_MAX_NAME_LENGTH = 200
_EMAIL: TypeAdapter[str] = TypeAdapter(EmailStr)


class BookingDetails(BaseModel):
    """Values as the LLM read them, not yet checked."""

    name: str | None = None
    email: str | None = None
    date: str | None = None
    time: str | None = None


class BookingDraft(BaseModel):
    id: UUID = Field(default_factory=uuid4)
    """Becomes the id of the booking, so that confirming twice can't save it twice."""

    name: str | None = None
    email: str | None = None
    interview_date: date | None = None
    interview_time: time | None = None
    awaiting_confirmation: bool = False

    def missing(self) -> list[str]:
        values = {
            "name": self.name,
            "email address": self.email,
            "interview date": self.interview_date,
            "interview time": self.interview_time,
        }
        return [label for label, value in values.items() if value is None]


def update_draft(
    draft: BookingDraft, details: BookingDetails, now: datetime
) -> tuple[BookingDraft, list[str]]:
    """Return the draft with every valid new value, and a message for each invalid one."""
    updated = draft.model_copy()
    problems: list[str] = []

    if details.name and (name := details.name.strip()):
        updated.name = name[:_MAX_NAME_LENGTH]

    if details.email:
        try:
            updated.email = _EMAIL.validate_python(details.email.strip())
        except ValidationError:
            problems.append(f"'{details.email}' doesn't look like a valid email address.")

    if details.date:
        try:
            updated.interview_date = date.fromisoformat(details.date.strip())
        except ValueError:
            problems.append("I couldn't understand the date.")

    if details.time:
        try:
            updated.interview_time = time.fromisoformat(details.time.strip()).replace(
                second=0, microsecond=0, tzinfo=None
            )
        except ValueError:
            problems.append("I couldn't understand the time.")

    if updated.interview_date and updated.interview_date < now.date():
        problems.append(f"{updated.interview_date:%d %B %Y} is in the past.")
        updated.interview_date = None
    elif (
        updated.interview_date
        and updated.interview_time
        and datetime.combine(updated.interview_date, updated.interview_time, now.tzinfo) <= now
    ):
        problems.append(f"{updated.interview_time:%H:%M} today has already passed.")
        updated.interview_time = None

    return updated, problems


def ask_for_missing(draft: BookingDraft) -> str:
    missing = draft.missing()
    listed = missing[0] if len(missing) == 1 else f"{', '.join(missing[:-1])} and {missing[-1]}"
    return f"To book the interview, I still need your {listed}."


def ask_for_confirmation(draft: BookingDraft) -> str:
    return (
        f"Please check your interview booking: {draft.name}, {draft.email}, "
        f"{draft.interview_date:%A %d %B %Y} at {draft.interview_time:%H:%M}. "
        "Shall I confirm it?"
    )
