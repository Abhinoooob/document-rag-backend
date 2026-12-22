import asyncio

import httpx2
import pytest
from openai import AsyncOpenAI

from app.core.errors import ChatModelError
from app.llm.base import ChatMessage
from app.llm.openai_compatible import OpenAICompatibleChatModel


@pytest.mark.parametrize(
    ("status", "hint"), [(403, "LLM_API_KEY"), (404, "LLM_MODEL"), (429, "limit"), (500, "error")]
)
def test_provider_errors_are_explained_and_logged(
    status: int, hint: str, caplog: pytest.LogCaptureFixture
) -> None:
    def refuse(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(status, json=[{"error": {"message": "Reason from provider"}}])

    async def ask() -> None:
        async with httpx2.AsyncClient(transport=httpx2.MockTransport(refuse)) as http_client:
            client = AsyncOpenAI(
                api_key="test", base_url="http://llm.test", http_client=http_client, max_retries=0
            )
            model = OpenAICompatibleChatModel(client, "test-model")
            await model.reply([ChatMessage(role="user", content="Hello")])

    with pytest.raises(ChatModelError, match=hint):
        asyncio.run(ask())
    assert "Reason from provider" in caplog.text
