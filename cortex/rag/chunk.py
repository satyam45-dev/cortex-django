"""Turning a document into embeddable chunks."""

from __future__ import annotations

import re
from dataclasses import dataclass

# Small enough that a chunk is mostly about one thing, which is what makes
# cosine similarity meaningful, and large enough to hold a whole argument.
DEFAULT_CHUNK_TOKENS = 500

# Boundaries are arbitrary with respect to meaning — the vendor and the date can
# land either side of one — and 10% is the usual price for insuring against it.
DEFAULT_OVERLAP_TOKENS = 50

CHARS_PER_TOKEN = 4
PARAGRAPH_SEPARATOR = "\n\n"
SEPARATOR_CHARS = len(PARAGRAPH_SEPARATOR)

# Tolerates the trailing spaces real documents are full of.
BLANK_LINE = re.compile(r"\n[ \t]*\n")


@dataclass(frozen=True)
class Chunk:
    """One embeddable slice of a document."""

    index: int
    content: str


def estimate_tokens(text: str) -> int:
    """Approximate a token count at four characters per token."""
    if not text:
        return 0
    return (len(text) + CHARS_PER_TOKEN - 1) // CHARS_PER_TOKEN


def chunk_text(text: str, max_tokens: int, overlap_tokens: int) -> list[Chunk]:
    """Split text into overlapping chunks of at most `max_tokens`."""
    if max_tokens <= 0:
        max_tokens = DEFAULT_CHUNK_TOKENS
    if overlap_tokens < 0:
        overlap_tokens = 0
    if overlap_tokens >= max_tokens:
        # An overlap as large as the chunk would make no forward progress.
        overlap_tokens = max_tokens // 2

    normalized = text.replace("\r\n", "\n").strip()
    if not normalized:
        return []

    max_chars = max_tokens * CHARS_PER_TOKEN
    overlap_chars = overlap_tokens * CHARS_PER_TOKEN
    # What a chunk holds besides its overlap prefix, so packing never reasons
    # about that prefix; the clamp above keeps this positive.
    body_max = max_chars - overlap_chars - SEPARATOR_CHARS

    chunks: list[Chunk] = []
    current: list[str] = []
    current_chars = 0
    carry = ""

    def flush() -> None:
        nonlocal current, current_chars, carry
        if not current:
            return
        content = PARAGRAPH_SEPARATOR.join(current)
        if carry:
            content = carry + PARAGRAPH_SEPARATOR + content
        chunks.append(Chunk(index=len(chunks), content=content))
        # Taken from the FULL emitted chunk, its own carry included.
        carry = tail_words(content, overlap_chars)
        current = []
        current_chars = 0

    for segment in _segments(normalized, body_max):
        size = len(segment)
        separator = SEPARATOR_CHARS if current else 0
        if current_chars + separator + size > body_max:
            flush()
            separator = 0
        current.append(segment)
        current_chars += separator + size
    flush()

    return chunks


def _segments(text: str, max_chars: int) -> list[str]:
    """Break text into pieces that each fit in `max_chars`."""
    out: list[str] = []
    for block in BLANK_LINE.split(text):
        paragraph = block.strip()
        if not paragraph:
            continue
        if len(paragraph) <= max_chars:
            out.append(paragraph)
        else:
            out.extend(_split_words(paragraph, max_chars))
    return out


def _split_words(paragraph: str, max_chars: int) -> list[str]:
    """Break an over-long paragraph at whitespace."""
    pieces: list[str] = []
    current: list[str] = []
    count = 0

    def emit() -> None:
        nonlocal count
        if count > 0:
            pieces.append("".join(current))
            current.clear()
            count = 0

    for word in paragraph.split():
        for part in _cut(word, max_chars):
            size = len(part)
            separator = 1 if count > 0 else 0
            if count + separator + size > max_chars:
                emit()
                separator = 0
            if separator:
                current.append(" ")
            current.append(part)
            count += separator + size
    emit()
    return pieces


def _cut(text: str, size: int) -> list[str]:
    """Slice into runs of at most `size` characters, unchanged when it fits."""
    if len(text) <= size:
        return [text]
    return [text[start : start + size] for start in range(0, len(text), size)]


def tail_words(text: str, chars: int) -> str:
    """The last `chars` characters, snapped **forward** to a word boundary."""
    if chars <= 0:
        return ""
    if len(text) <= chars:
        return text.strip()

    tail = text[-chars:]
    match = re.search(r"\s", tail)
    if match is not None:
        tail = tail[match.start() :]
    return tail.strip()
