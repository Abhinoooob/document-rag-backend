"""Text extraction from uploaded files."""

import codecs
from bisect import bisect_right
from dataclasses import dataclass
from enum import StrEnum
from io import BytesIO
from pathlib import PurePath

from pypdf import PdfReader
from pypdf.errors import PyPdfError

from app.core.errors import UnreadableDocumentError, UnsupportedFileTypeError

_PAGE_SEPARATOR = "\n\n"


class FileType(StrEnum):
    PDF = "pdf"
    TXT = "txt"


@dataclass(frozen=True, slots=True)
class ExtractedText:
    text: str
    page_starts: tuple[int, ...] = ()
    """Offset in `text` where each page begins. Empty when the file has no pages."""

    @property
    def page_count(self) -> int | None:
        return len(self.page_starts) or None

    def page_at(self, offset: int) -> int | None:
        """Return the 1-based page that contains `offset`."""
        return bisect_right(self.page_starts, offset) or None


def detect_file_type(filename: str) -> FileType:
    extension = PurePath(filename).suffix.lower().removeprefix(".")
    try:
        return FileType(extension)
    except ValueError as error:
        raise UnsupportedFileTypeError("Only .pdf and .txt files are supported.") from error


def extract_text(content: bytes, file_type: FileType) -> ExtractedText:
    match file_type:
        case FileType.PDF:
            extracted = _extract_pdf(content)
        case FileType.TXT:
            extracted = ExtractedText(_decode_text(content))
    if not extracted.text.strip():
        raise UnreadableDocumentError(
            "The file contains no extractable text. Scanned PDFs need OCR, which is not supported."
        )
    return extracted


def _extract_pdf(content: bytes) -> ExtractedText:
    try:
        reader = PdfReader(BytesIO(content))
        if reader.is_encrypted and not reader.decrypt(""):
            raise UnreadableDocumentError("The PDF is password protected.")
        pages = [_clean(page.extract_text()) for page in reader.pages]
    except UnreadableDocumentError:
        raise
    except (PyPdfError, ValueError, KeyError, TypeError, AttributeError, IndexError) as error:
        # Damaged PDFs can make pypdf raise built-in errors as well as its own.
        raise UnreadableDocumentError("The PDF is damaged or not a valid PDF.") from error

    starts: list[int] = []
    offset = 0
    for page in pages:
        starts.append(offset)
        offset += len(page) + len(_PAGE_SEPARATOR)
    return ExtractedText(_PAGE_SEPARATOR.join(pages), tuple(starts))


def _clean(text: str) -> str:
    """Drop characters that databases reject: NUL and unpaired surrogates."""
    return text.replace("\x00", "").encode("utf-8", "ignore").decode("utf-8")


def _decode_text(content: bytes) -> str:
    if content.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        encodings = ["utf-16"]
    else:
        encodings = ["utf-8-sig", "cp1252"]
    for encoding in encodings:
        try:
            text = content.decode(encoding)
        except UnicodeDecodeError:
            continue
        if "\x00" not in text:
            return text
    raise UnreadableDocumentError("The .txt file is not readable text.")
