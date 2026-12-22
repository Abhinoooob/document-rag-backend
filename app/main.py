"""Application entry point: `uvicorn app.main:app`."""

import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.api import documents
from app.api.dependencies import Resources
from app.core.config import Settings
from app.core.errors import AppError
from app.db.session import Database
from app.embeddings.base import Embedder
from app.embeddings.factory import create_embedder
from app.vectorstore.factory import create_vector_store

logger = logging.getLogger(__name__)


def create_app(
    settings: Settings | None = None,
    embedder_factory: Callable[[Settings], Embedder] = create_embedder,
) -> FastAPI:
    app_settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        embedder = embedder_factory(app_settings)
        database = Database(app_settings.database_url)
        vector_store = create_vector_store(app_settings, embedder)
        try:
            await database.create_tables()
            await vector_store.prepare()
            app.state.resources = Resources(app_settings, database, embedder, vector_store)
            yield
        finally:
            await vector_store.close()
            await database.close()

    app = FastAPI(title="Document Ingestion and RAG Backend", version="0.1.0", lifespan=lifespan)
    app.add_exception_handler(AppError, _handle_app_error)
    app.include_router(documents.router, prefix="/api/v1")
    return app


async def _handle_app_error(request: Request, error: Exception) -> JSONResponse:
    status_code = error.status_code if isinstance(error, AppError) else 500
    if status_code >= 500:
        logger.error("%s %s failed", request.method, request.url.path, exc_info=error)
    return JSONResponse(status_code=status_code, content={"detail": str(error)})


app = create_app()
