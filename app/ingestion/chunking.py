"""Chunking strategies.

Each strategy returns spans of the original text, so every chunk can be traced
back to its exact position and page.
"""

import re
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

from app.core.errors import InvalidChunkingError

_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+|(?<=[。！？।])\s*|\n\s*\n")  # noqa: RUF001


class ChunkingStrategy(StrEnum):
    FIXED_SIZE = "fixed_size"
    SENTENCE = "sentence"


@dataclass(frozen=True, slots=True)
class Span:
    start: int
    end: int


class Chunker(Protocol):
    def split(self, text: str) -> list[Span]: ...


@dataclass(frozen=True, slots=True)
class FixedSizeChunker:
    """Windows of `size` characters, each repeating the last `overlap` of the one before."""

    size: int
    overlap: int

    def split(self, text: str) -> list[Span]:
        return _windows(text, Span(0, len(text)), self.size, self.overlap)


@dataclass(frozen=True, slots=True)
class SentenceChunker:
    """Whole sentences packed up to `size` characters.

    A chunk starts with the last sentences of the one before, as many as fit in
    `overlap`. A sentence longer than `size` is cut into fixed-size windows.
    """

    size: int
    overlap: int

    def split(self, text: str) -> list[Span]:
        chunks: list[Span] = []
        current: list[Span] = []
        for sentence in self._sentences(text):
            if current and sentence.end - current[0].start > self.size:
                chunks.append(Span(current[0].start, current[-1].end))
                current = self._carry_over(current, sentence)
            current.append(sentence)
        if current:
            chunks.append(Span(current[0].start, current[-1].end))
        return chunks

    def _carry_over(self, previous: list[Span], following: Span) -> list[Span]:
        end = previous[-1].end
        return [
            sentence
            for sentence in previous
            if end - sentence.start <= self.overlap and following.end - sentence.start <= self.size
        ]

    def _sentences(self, text: str) -> list[Span]:
        sentences: list[Span] = []
        start = 0
        for end, next_start in [
            *((match.start(), match.end()) for match in _SENTENCE_BREAK.finditer(text)),
            (len(text), len(text)),
        ]:
            sentence = _trim(text, Span(start, end))
            if sentence.end - sentence.start > self.size:
                sentences.extend(_windows(text, sentence, self.size, overlap=0))
            elif sentence.end > sentence.start:
                sentences.append(sentence)
            start = next_start
        return sentences


def create_chunker(strategy: ChunkingStrategy, size: int, overlap: int) -> Chunker:
    if size <= 0 or not 0 <= overlap < size:
        raise InvalidChunkingError("chunk_overlap must be at least 0 and less than chunk_size.")
    match strategy:
        case ChunkingStrategy.FIXED_SIZE:
            return FixedSizeChunker(size, overlap)
        case ChunkingStrategy.SENTENCE:
            return SentenceChunker(size, overlap)


def _windows(text: str, span: Span, size: int, overlap: int) -> list[Span]:
    windows: list[Span] = []
    for start in range(span.start, span.end, size - overlap):
        end = min(start + size, span.end)
        window = _trim(text, Span(start, end))
        if window.end > window.start:
            windows.append(window)
        if end == span.end:
            break
    return windows


def _trim(text: str, span: Span) -> Span:
    """Exclude surrounding whitespace."""
    part = text[span.start : span.end]
    start = span.start + len(part) - len(part.lstrip())
    return Span(start, max(start, span.start + len(part.rstrip())))
