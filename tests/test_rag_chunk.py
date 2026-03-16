"""Paragraph-first chunking, and the cap that holds unconditionally."""

from __future__ import annotations

from itertools import pairwise

import pytest

from cortex.rag.chunk import (
    CHARS_PER_TOKEN,
    Chunk,
    chunk_text,
    estimate_tokens,
    tail_words,
)

PARAGRAPH = (
    "The vendor confirmed the integration date would slip. "
    "Procurement was notified the same afternoon and asked for a revised schedule. "
)


def a_document(paragraphs: int) -> str:
    return "\n\n".join(f"Paragraph {i}. {PARAGRAPH}" for i in range(paragraphs))


def assert_within_cap(chunks: list[Chunk], max_tokens: int) -> None:
    for chunk in chunks:
        assert estimate_tokens(chunk.content) <= max_tokens, chunk.content


@pytest.mark.parametrize(("text", "expected"), [("", 0), ("a", 1), ("abcd", 1), ("abcde", 2)])
def test_estimate_tokens_rounds_up_at_four_characters_each(text: str, expected: int) -> None:
    assert estimate_tokens(text) == expected


@pytest.mark.parametrize("text", ["", "   \n\t  "])
def test_an_empty_document_produces_no_chunks(text: str) -> None:
    assert chunk_text(text, 100, 10) == []


def test_every_chunk_fits_the_cap_including_its_overlap() -> None:
    chunks = chunk_text(a_document(40), 60, 6)

    assert len(chunks) > 1
    assert_within_cap(chunks, 60)
    assert [c.index for c in chunks] == list(range(len(chunks)))


def test_a_paragraph_longer_than_the_budget_is_packed_at_word_boundaries() -> None:
    chunks = chunk_text(PARAGRAPH * 20, 40, 4)

    assert len(chunks) > 1
    assert_within_cap(chunks, 40)
    # No word was cut in half: every chunk's own words are real words.
    words = set(PARAGRAPH.split())
    for chunk in chunks:
        assert set(chunk.content.split()) <= words


def test_a_single_word_longer_than_the_budget_is_hard_cut() -> None:
    """Mangling a blob is harmless; a chunk over the embedding model's input
    limit fails the API call and takes the whole indexing run with it."""
    blob = "x" * 500

    chunks = chunk_text(blob, 20, 2)

    assert len(chunks) > 1
    assert_within_cap(chunks, 20)
    assert "".join(c.content for c in chunks).count("x") >= 500


def test_consecutive_chunks_overlap_at_a_word_boundary_within_the_allowance() -> None:
    max_tokens, overlap_tokens = 60, 6
    overlap_chars = overlap_tokens * CHARS_PER_TOKEN

    chunks = chunk_text(a_document(30), max_tokens, overlap_tokens)

    assert len(chunks) > 2
    for previous, following in pairwise(chunks):
        head = following.content.split("\n\n")[0]
        assert len(head) <= overlap_chars
        assert previous.content.endswith(head)


def test_zero_overlap_repeats_nothing() -> None:
    chunks = chunk_text(a_document(30), 60, 0)

    assert len(chunks) > 1
    assert_within_cap(chunks, 60)
    for previous, following in pairwise(chunks):
        assert not previous.content.endswith(following.content.split("\n\n")[0])


def test_an_overlap_as_large_as_the_chunk_is_clamped_and_still_makes_progress() -> None:
    chunks = chunk_text(a_document(30), 60, 60)

    assert len(chunks) > 1
    assert_within_cap(chunks, 60)
    assert len({c.content for c in chunks}) == len(chunks)


def test_a_non_positive_max_falls_back_to_the_default() -> None:
    assert chunk_text(a_document(3), 0, 10) == chunk_text(a_document(3), 500, 10)


def test_windows_line_endings_produce_the_same_chunks() -> None:
    document = a_document(20)

    assert chunk_text(document.replace("\n", "\r\n"), 60, 6) == chunk_text(document, 60, 6)


def test_a_blank_line_with_trailing_spaces_still_splits_paragraphs() -> None:
    chunks = chunk_text("First idea.\n   \nSecond idea.", 500, 0)

    assert chunks == [Chunk(index=0, content="First idea.\n\nSecond idea.")]


def test_tail_words_snaps_forward_so_the_overlap_never_grows() -> None:
    assert tail_words("short", 100) == "short"
    assert tail_words("alpha beta gamma", 8) == "gamma"
    assert len(tail_words("alpha beta gamma", 8)) <= 8
    assert tail_words("anything", 0) == ""
