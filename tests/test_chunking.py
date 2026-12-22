import pytest

from app.core.errors import InvalidChunkingError
from app.ingestion.chunking import ChunkingStrategy, create_chunker


def split(strategy: ChunkingStrategy, text: str, size: int, overlap: int) -> list[str]:
    spans = create_chunker(strategy, size, overlap).split(text)
    return [text[span.start : span.end] for span in spans]


def test_fixed_size_windows_overlap_and_cover_the_text() -> None:
    assert split(ChunkingStrategy.FIXED_SIZE, "abcdefghij", 4, 1) == ["abcd", "defg", "ghij"]


def test_sentence_chunks_keep_sentences_whole_and_carry_overlap() -> None:
    text = "One is here. Two is here. Three is here. Four is here."
    assert split(ChunkingStrategy.SENTENCE, text, 28, 14) == [
        "One is here. Two is here.",
        "Two is here. Three is here.",
        "Three is here. Four is here.",
    ]


def test_sentence_longer_than_the_chunk_size_is_cut() -> None:
    chunks = split(ChunkingStrategy.SENTENCE, "Short one. " + "x" * 25 + ". End.", 10, 0)
    assert chunks == ["Short one.", "x" * 10, "x" * 10, "xxxxx.", "End."]


@pytest.mark.parametrize("strategy", ChunkingStrategy)
@pytest.mark.parametrize(("size", "overlap"), [(100, 0), (100, 99), (250, 60), (5000, 100)])
def test_no_text_is_lost_and_no_chunk_is_too_long(
    strategy: ChunkingStrategy, size: int, overlap: int
) -> None:
    text = "\n\n".join(f"Paragraph {i}. " + f"Word{i} again! " * (i % 9) for i in range(60))
    spans = create_chunker(strategy, size, overlap).split(text)
    covered = {offset for span in spans for offset in range(span.start, span.end)}
    assert all(offset in covered or char.isspace() for offset, char in enumerate(text))
    assert all(0 < span.end - span.start <= size for span in spans)


@pytest.mark.parametrize("strategy", ChunkingStrategy)
def test_overlap_must_be_smaller_than_size(strategy: ChunkingStrategy) -> None:
    with pytest.raises(InvalidChunkingError):
        create_chunker(strategy, 100, 100)
