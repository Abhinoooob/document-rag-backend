import asyncio
from typing import Any
from uuid import UUID

import httpx2
import pytest
from fastapi.testclient import TestClient

from app.api.dependencies import Resources
from app.core.errors import VectorStoreError
from app.vectorstore.base import SearchHit
from tests.conftest import make_pdf

URL = "/api/v1/documents"
PAGES = [
    [f"Solar panels turn sunlight into power. Fact number {i}." for i in range(20)],
    [f"Whales sing across the ocean. Fact number {i}." for i in range(20)],
]


def upload(client: TestClient, name: str, content: bytes, **form: str | int) -> httpx2.Response:
    data = {"chunking_strategy": "sentence", **form}
    return client.post(URL, files={"file": (name, content)}, data=data)


def search(client: TestClient, query: str, document_ids: list[UUID] | None) -> list[SearchHit]:
    resources: Resources = client.app.state.resources  # type: ignore[attr-defined]

    async def run() -> list[SearchHit]:
        vector = await resources.embedder.embed_query(query)
        return await resources.vector_store.search(vector, limit=3, document_ids=document_ids)

    return asyncio.run(run())


@pytest.mark.parametrize("strategy", ["fixed_size", "sentence"])
@pytest.mark.parametrize("name", ["facts.pdf", "facts.txt"])
def test_ingests_both_file_types_with_both_strategies(
    client: TestClient, name: str, strategy: str
) -> None:
    is_pdf = name.endswith(".pdf")
    text = "\n\n".join("\n".join(page) for page in PAGES)
    content = make_pdf(PAGES) if is_pdf else text.encode()

    response = upload(
        client, name, content, chunking_strategy=strategy, chunk_size=300, chunk_overlap=60
    )

    assert response.status_code == 201, response.text
    document = response.json()
    assert document["chunking_strategy"] == strategy
    assert document["page_count"] == (2 if is_pdf else None)
    assert client.get(f"{URL}/{document['id']}").json() == document
    assert client.get(URL).json() == [document]

    chunks = client.get(f"{URL}/{document['id']}/chunks").json()
    assert len(chunks) == document["chunk_count"] > 2
    assert {chunk["page_number"] for chunk in chunks} == ({1, 2} if is_pdf else {None})
    if strategy == "sentence":
        assert all(chunk["text"].endswith(".") for chunk in chunks)

    best = search(client, "whales sing ocean", [UUID(document["id"])])[0]
    assert "Whales" in best.text
    assert str(best.chunk_id) in {chunk["id"] for chunk in chunks}


def test_delete_removes_metadata_and_vectors(client: TestClient) -> None:
    kept = upload(client, "kept.txt", b"Whales sing.").json()
    removed = upload(client, "removed.txt", b"Whales sing loudly.").json()

    assert client.delete(f"{URL}/{removed['id']}").status_code == 204

    assert client.get(f"{URL}/{removed['id']}").status_code == 404
    assert client.get(f"{URL}/{removed['id']}/chunks").status_code == 404
    assert client.delete(f"{URL}/{removed['id']}").status_code == 404
    assert {str(hit.document_id) for hit in search(client, "whales", None)} == {kept["id"]}


@pytest.mark.parametrize(
    ("name", "content", "status"),
    [
        ("notes.docx", b"text", 415),
        ("noextension", b"text", 415),
        ("empty.txt", b"  \n", 422),
        ("binary.txt", b"\x00\x01\x02", 422),
        ("broken.pdf", b"not a pdf", 422),
        ("blank.pdf", make_pdf([[]]), 422),
        ("locked.pdf", make_pdf([["Secret"]], password="pw"), 422),
        ("large.txt", b"a" * 100_001, 413),
    ],
)
def test_rejects_unusable_files(client: TestClient, name: str, content: bytes, status: int) -> None:
    response = upload(client, name, content)
    assert response.status_code == status
    assert isinstance(response.json()["detail"], str)
    assert client.get(URL).json() == []


@pytest.mark.parametrize(
    "form",
    [
        {"chunking_strategy": "unknown"},
        {"chunk_size": 200, "chunk_overlap": 200},
        {"chunk_size": 0},
    ],
)
def test_rejects_invalid_options(client: TestClient, form: dict[str, Any]) -> None:
    assert upload(client, "a.txt", b"Hello.", **form).status_code == 422


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16", "cp1252"])
def test_reads_common_text_encodings(client: TestClient, encoding: str) -> None:
    document = upload(client, "menu.txt", "Café crème.".encode(encoding)).json()
    chunks = client.get(f"{URL}/{document['id']}/chunks").json()
    assert chunks[0]["text"] == "Café crème."


def test_vectors_are_removed_when_the_database_write_fails(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fail(*args: object) -> None:
        raise VectorStoreError("stand-in for any failed write")

    monkeypatch.setattr("app.db.documents.DocumentRepository.add", fail)
    assert upload(client, "a.txt", b"Whales sing.").status_code == 502
    assert search(client, "whales", None) == []
