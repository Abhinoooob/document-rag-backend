import json
from uuid import uuid4

import pytest
from fakeredis import FakeAsyncRedis
from fastapi.testclient import TestClient
from redis.asyncio import Redis

from app.core.config import Settings
from app.main import create_app
from tests.conftest import ScriptedChatModel, WordHashEmbedder

DETAILS = {
    "name": "Asha Rai",
    "email": "asha@example.org",
    "date": "2099-03-05",
    "time": "15:30",
}


def send(client: TestClient, message: str, session_id: str | None = None) -> dict[str, object]:
    response = client.post("/api/v1/chat", json={"message": message, "session_id": session_id})
    assert response.status_code == 200, response.text
    body: dict[str, object] = response.json()
    return body


def upload(client: TestClient, text: str) -> str:
    response = client.post(
        "/api/v1/documents",
        files={"file": ("facts.txt", text.encode())},
        data={"chunking_strategy": "sentence"},
    )
    return str(response.json()["id"])


def bookings(client: TestClient) -> list[dict[str, str]]:
    result: list[dict[str, str]] = client.get("/api/v1/bookings").json()
    return result


def test_follow_up_question_uses_history_and_the_rewritten_query(
    client: TestClient, chat_model: ScriptedChatModel
) -> None:
    upload(client, "Whales sing in the ocean.")
    upload(client, "Whales sing in the ocean.")
    upload(client, "Solar panels make power.")

    chat_model.will_understand("search_documents", search_query="whales sing")
    first = send(client, "Do whales sing?")
    chat_model.will_understand("search_documents", search_query="where do whales sing ocean")
    second = send(client, "Where do they do it?", str(first["session_id"]))

    assert second["session_id"] == first["session_id"]
    sources = second["sources"]
    assert isinstance(sources, list)
    assert [source["text"] for source in sources] == [
        "Whales sing in the ocean.",
        "Solar panels make power.",
    ]
    interpretation, answer = chat_model.prompts[-2:]
    assert "Do whales sing?" in interpretation[-1].content
    assert [message.content for message in answer[1:3]] == [
        "Do whales sing?",
        "Scripted answer [1]",
    ]
    assert "[1] facts.txt\nWhales sing in the ocean." in answer[-1].content


def test_search_can_be_limited_to_documents(
    client: TestClient, chat_model: ScriptedChatModel
) -> None:
    upload(client, "Whales sing in the ocean.")
    solar = upload(client, "Solar panels make power.")
    chat_model.will_understand("search_documents", search_query="whales")
    body = {"message": "Whales?", "document_ids": [solar]}
    sources = client.post("/api/v1/chat", json=body).json()["sources"]
    assert [source["document_id"] for source in sources] == [solar]


def test_question_without_documents_is_not_sent_to_the_llm_for_an_answer(
    client: TestClient, chat_model: ScriptedChatModel
) -> None:
    chat_model.will_understand("search_documents", search_query="whales")
    assert "couldn't find" in str(send(client, "Whales?")["answer"])
    assert len(chat_model.prompts) == 1


def test_booking_is_collected_over_turns_and_saved_only_after_confirmation(
    client: TestClient, chat_model: ScriptedChatModel
) -> None:
    chat_model.will_understand("book_interview", name=DETAILS["name"])
    turn = send(client, "Book an interview for Asha Rai")
    session_id = str(turn["session_id"])
    assert "email address, interview date and interview time" in str(turn["answer"])

    chat_model.will_understand("conversation")
    send(client, "Give me a second", session_id)

    chat_model.will_understand(
        "book_interview", **{k: DETAILS[k] for k in ("email", "date", "time")}
    )
    turn = send(client, "asha@example.org, 5 March 2099, half past three", session_id)
    assert "Thursday 05 March 2099 at 15:30" in str(turn["answer"])
    assert turn["booking"] is None
    assert bookings(client) == []

    chat_model.will_understand("book_interview", decision="confirm")
    turn = send(client, "Yes", session_id)
    [saved] = bookings(client)
    assert turn["booking"] == saved
    assert (saved["name"], saved["email"]) == (DETAILS["name"], DETAILS["email"])
    assert (saved["interview_date"], saved["interview_time"]) == ("2099-03-05", "15:30:00")
    assert client.get(f"/api/v1/bookings/{saved['id']}").json() == saved

    chat_model.will_understand("book_interview", decision="confirm")
    assert "I still need" in str(send(client, "Yes", session_id)["answer"])
    assert len(bookings(client)) == 1


def test_details_given_with_a_yes_must_be_confirmed_first(
    client: TestClient, chat_model: ScriptedChatModel
) -> None:
    chat_model.will_understand("book_interview", **DETAILS, decision="confirm")
    session_id = str(send(client, "Book it, yes I confirm")["session_id"])
    assert bookings(client) == []

    chat_model.will_understand("book_interview", time="16:00", decision="confirm")
    assert "at 16:00" in str(send(client, "Yes, but at 4 pm", session_id)["answer"])
    assert bookings(client) == []

    chat_model.will_understand("book_interview", decision="confirm")
    send(client, "Yes", session_id)
    assert [booking["interview_time"] for booking in bookings(client)] == ["16:00:00"]


def test_cancelling_forgets_the_draft(client: TestClient, chat_model: ScriptedChatModel) -> None:
    chat_model.will_understand("book_interview", **DETAILS)
    session_id = str(send(client, "Book it")["session_id"])
    chat_model.will_understand("conversation", decision="cancel")
    assert "No booking was saved" in str(send(client, "Forget it", session_id)["answer"])

    chat_model.will_understand("book_interview")
    send(client, "Book an interview", session_id)
    prompt = json.loads(chat_model.prompts[-1][-1].content)
    assert prompt["unfinished_booking"] is None


def test_a_saved_booking_is_not_reported_as_cancelled(
    client: TestClient, chat_model: ScriptedChatModel
) -> None:
    chat_model.will_understand("book_interview", **DETAILS)
    session_id = str(send(client, "Book it")["session_id"])
    chat_model.will_understand("book_interview", decision="confirm")
    send(client, "Yes", session_id)

    chat_model.will_understand("book_interview", decision="cancel")
    assert "can't change or cancel" in str(send(client, "Cancel it", session_id)["answer"])
    assert len(bookings(client)) == 1


def test_history_can_be_read_and_deleted_and_keeps_only_recent_messages(
    client: TestClient, chat_model: ScriptedChatModel
) -> None:
    session_id = str(uuid4())
    for number in range(12):
        chat_model.will_understand("conversation")
        send(client, f"Message {number}", session_id)
    messages = client.get(f"/api/v1/chat/{session_id}").json()
    assert len(messages) == 20
    assert messages[0] == {"role": "user", "content": "Message 2"}

    assert client.delete(f"/api/v1/chat/{session_id}").status_code == 204
    assert client.get(f"/api/v1/chat/{session_id}").json() == []


def test_second_message_is_refused_while_the_first_is_being_answered(settings: Settings) -> None:
    redis = FakeAsyncRedis(decode_responses=True)
    app = create_app(
        settings,
        embedder_factory=lambda _: WordHashEmbedder(),
        chat_model_factory=lambda _: ScriptedChatModel(),
        redis_factory=lambda _: redis,
    )
    session_id = str(uuid4())
    with TestClient(app) as client:
        assert client.portal is not None
        client.portal.call(redis.set, f"chat:{session_id}:lock", "another request")
        body = {"message": "Hello", "session_id": session_id}
        assert client.post("/api/v1/chat", json=body).status_code == 409


@pytest.mark.parametrize("missing", ["key", "redis"])
def test_missing_service_is_reported_and_ingestion_still_works(
    settings: Settings, missing: str
) -> None:
    app = create_app(
        settings,
        embedder_factory=lambda _: WordHashEmbedder(),
        chat_model_factory=lambda _: None if missing == "key" else ScriptedChatModel(),
        redis_factory=lambda _: Redis.from_url("redis://127.0.0.1:1/0"),
    )
    with TestClient(app) as client:
        response = client.post("/api/v1/chat", json={"message": "Hello"})
        assert response.status_code == 503
        assert ("LLM_API_KEY" if missing == "key" else "REDIS_URL") in response.json()["detail"]
        assert upload(client, "Whales sing.")


def test_blank_message_is_rejected(client: TestClient) -> None:
    assert client.post("/api/v1/chat", json={"message": "  "}).status_code == 422
