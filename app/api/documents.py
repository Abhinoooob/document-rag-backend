"""Document ingestion endpoints."""

from pathlib import PureWindowsPath
from typing import Annotated, Any
from uuid import UUID

from fastapi import APIRouter, File, Form, Query, UploadFile, status

from app.api.dependencies import DocumentRepositoryDep, IngestionServiceDep, ResourcesDep
from app.api.schemas import ChunkResponse, DocumentResponse, ErrorResponse
from app.core.errors import DocumentNotFoundError, FileTooLargeError
from app.ingestion.chunking import ChunkingStrategy
from app.ingestion.service import ChunkingOptions

router = APIRouter(prefix="/documents", tags=["documents"])

_MAX_FILENAME_LENGTH = 255
_NOT_FOUND: dict[int | str, dict[str, Any]] = {404: {"model": ErrorResponse}}

Limit = Annotated[int, Query(ge=1, le=200)]
Offset = Annotated[int, Query(ge=0)]


@router.post(
    "",
    status_code=status.HTTP_201_CREATED,
    responses={code: {"model": ErrorResponse} for code in (413, 415, 502)},
)
async def ingest_document(
    service: IngestionServiceDep,
    resources: ResourcesDep,
    file: Annotated[UploadFile, File(description="A .pdf or .txt file")],
    chunking_strategy: Annotated[ChunkingStrategy, Form()],
    # The default model reads at most 512 tokens, about 2,000 English characters.
    chunk_size: Annotated[int, Form(ge=100, le=2000, description="Characters")] = 1000,
    chunk_overlap: Annotated[int, Form(ge=0, description="Characters")] = 150,
) -> DocumentResponse:
    """Extract, chunk and embed a file, then store its vectors and metadata."""
    max_bytes = resources.settings.max_upload_bytes
    content = await file.read(max_bytes + 1)
    if len(content) > max_bytes:
        raise FileTooLargeError(f"The file is larger than {max_bytes} bytes.")
    # Some clients send a full path. PureWindowsPath splits on both / and \.
    filename = PureWindowsPath(file.filename or "").name[-_MAX_FILENAME_LENGTH:]
    document = await service.ingest(
        filename, content, ChunkingOptions(chunking_strategy, chunk_size, chunk_overlap)
    )
    return DocumentResponse.model_validate(document)


@router.get("")
async def list_documents(
    repository: DocumentRepositoryDep, limit: Limit = 50, offset: Offset = 0
) -> list[DocumentResponse]:
    documents = await repository.list(limit=limit, offset=offset)
    return [DocumentResponse.model_validate(document) for document in documents]


@router.get("/{document_id}", responses=_NOT_FOUND)
async def get_document(document_id: UUID, repository: DocumentRepositoryDep) -> DocumentResponse:
    document = await repository.get(document_id)
    if document is None:
        raise DocumentNotFoundError("Document not found.")
    return DocumentResponse.model_validate(document)


@router.get("/{document_id}/chunks", responses=_NOT_FOUND)
async def list_document_chunks(
    document_id: UUID, repository: DocumentRepositoryDep, limit: Limit = 50, offset: Offset = 0
) -> list[ChunkResponse]:
    if await repository.get(document_id) is None:
        raise DocumentNotFoundError("Document not found.")
    chunks = await repository.list_chunks(document_id, limit=limit, offset=offset)
    return [ChunkResponse.model_validate(chunk) for chunk in chunks]


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT, responses=_NOT_FOUND)
async def delete_document(document_id: UUID, service: IngestionServiceDep) -> None:
    await service.delete(document_id)
