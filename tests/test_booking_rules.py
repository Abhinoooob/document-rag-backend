from datetime import date, datetime, time
from zoneinfo import ZoneInfo

import pytest

from app.chat.booking import BookingDetails, BookingDraft, ask_for_missing, update_draft

NOW = datetime(2030, 5, 10, 14, 0, tzinfo=ZoneInfo("Asia/Kathmandu"))


def test_valid_values_are_kept_and_the_rest_is_asked_for() -> None:
    details = BookingDetails(name=" Asha Rai ", email="asha@example.org", date="2030-05-12")
    draft, problems = update_draft(BookingDraft(), details, NOW)
    assert problems == []
    assert (draft.name, draft.email) == ("Asha Rai", "asha@example.org")
    assert draft.interview_date == date(2030, 5, 12)
    assert ask_for_missing(draft) == "To book the interview, I still need your interview time."


@pytest.mark.parametrize(
    ("details", "problem", "missing"),
    [
        (BookingDetails(email="asha@"), "valid email", "email address"),
        (BookingDetails(date="next week"), "understand the date", "interview date"),
        (BookingDetails(date="2030-05-09"), "in the past", "interview date"),
        (BookingDetails(time="25:00"), "understand the time", "interview time"),
        (BookingDetails(date="2030-05-10", time="13:59"), "already passed", "interview time"),
    ],
)
def test_invalid_values_are_explained_and_not_kept(
    details: BookingDetails, problem: str, missing: str
) -> None:
    draft, problems = update_draft(BookingDraft(), details, NOW)
    assert len(problems) == 1
    assert problem in problems[0]
    assert missing in draft.missing()


def test_a_later_time_today_is_accepted() -> None:
    draft, problems = update_draft(
        BookingDraft(), BookingDetails(date="2030-05-10", time="14:01"), NOW
    )
    assert problems == []
    assert draft.interview_time == time(14, 1)
