import math
import re
import zlib
from collections import deque
from collections.abc import Iterator, Sequence
from io import BytesIO
from pathlib import Path

import pytest
from fakeredis import FakeAsyncRedis
from fastapi.testclient import TestClient
from pydantic import BaseModel
from reportlab.pdfgen.canvas import Canvas

from app.core.config import Settings
from app.llm.base import ChatMessage
from app.main import create_app


class WordHashEmbedder:
    """Offline stand-in for a model: texts that share words get similar vectors."""

    model_name = "test-word-hash"
    dimension = 512

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    async def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension
        for word in re.findall(r"\w+", text.lower()):
            vector[zlib.crc32(word.encode()) % self.dimension] += 1.0
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]


class ScriptedChatModel:
    """Stand-in for an LLM: returns prepared interpretations and records its prompts."""

    def __init__(self) -> None:
        self.interpretations: deque[dict[str, str]] = deque()
        self.prompts: list[Sequence[ChatMessage]] = []

    def will_understand(self, intent: str, **values: str) -> None:
        self.interpretations.append({"intent": intent, **values})

    async def reply(self, messages: Sequence[ChatMessage]) -> str:
        self.prompts.append(messages)
        return "Scripted answer【1†L1-L4】"

    async def extract[T: BaseModel](self, messages: Sequence[ChatMessage], schema: type[T]) -> T:
        self.prompts.append(messages)
        empty = {"name": None, "email": None, "date": None, "time": None}
        defaults = {**empty, "search_query": "", "decision": "none"}
        return schema.model_validate({**defaults, **self.interpretations.popleft()})


@pytest.fixture
def chat_model() -> ScriptedChatModel:
    return ScriptedChatModel()


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        database_url=f"sqlite+aiosqlite:///{(tmp_path / 'app.db').as_posix()}",
        qdrant_url=None,
        qdrant_path=tmp_path / "qdrant",
        max_upload_bytes=100_000,
    )


@pytest.fixture
def client(settings: Settings, chat_model: ScriptedChatModel) -> Iterator[TestClient]:
    app = create_app(
        settings,
        embedder_factory=lambda _: WordHashEmbedder(),
        chat_model_factory=lambda _: chat_model,
        redis_factory=lambda _: FakeAsyncRedis(decode_responses=True),
    )
    with TestClient(app) as test_client:
        yield test_client


def make_pdf(pages: Sequence[Sequence[str]], password: str | None = None) -> bytes:
    buffer = BytesIO()
    canvas = Canvas(buffer, encrypt=password)
    for lines in pages:
        for number, line in enumerate(lines):
            canvas.drawString(50, 780 - 16 * number, line)
        canvas.showPage()
    canvas.save()
    return buffer.getvalue()
