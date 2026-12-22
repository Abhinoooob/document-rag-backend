"""Domain errors. The API layer maps each one to its HTTP status."""

from typing import ClassVar


class AppError(Exception):
    status_code: ClassVar[int] = 500


class DocumentNotFoundError(AppError):
    status_code = 404


class BookingNotFoundError(AppError):
    status_code = 404


class SessionBusyError(AppError):
    status_code = 409


class FileTooLargeError(AppError):
    status_code = 413


class UnsupportedFileTypeError(AppError):
    status_code = 415


class UnreadableDocumentError(AppError):
    """The file has a supported type but no usable text can be read from it."""

    status_code = 422


class InvalidChunkingError(AppError):
    status_code = 422


class EmbeddingError(AppError):
    status_code = 502


class VectorStoreError(AppError):
    status_code = 502


class ChatModelError(AppError):
    status_code = 502


class ChatNotConfiguredError(AppError):
    status_code = 503
