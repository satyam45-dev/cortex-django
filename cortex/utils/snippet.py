"""Windowing a document's content around a search match."""

from __future__ import annotations

# One listing row's match context.
SNIPPET_CHARS = 200
# Leading context, so the match is not flush against the left edge.
LEAD_CHARS = SNIPPET_CHARS // 4


def snippet_around(content: str, query: str) -> str:
    """Window `content` to 200 characters around the first case-insensitive
    occurrence of `query`; from the start when there is no query."""
    text = content.strip()

    start = 0
    if query:
        index = index_fold(text, query)
        if index > 0:
            start = max(index - LEAD_CHARS, 0)

    windowed = text[start:]
    truncated = len(windowed) > SNIPPET_CHARS
    if truncated:
        windowed = windowed[:SNIPPET_CHARS]
    snippet = windowed + "…" if truncated else windowed
    if start > 0:
        snippet = "…" + snippet
    return snippet.replace("\n", " ")


def index_fold(haystack: str, needle: str) -> int:
    """The index of the first case-insensitive occurrence of `needle`, or -1.

    Folded per character rather than by lowering the whole string: `str.lower()`
    changes the LENGTH of a handful of code points (İ becomes two characters), so
    an index found in a lowered copy can point into the wrong place in the
    original. Per character it is the 1:1 mapping the Go version relies on.
    """
    span = len(needle)
    if not span or span > len(haystack):
        return -1
    folded = [character.lower() for character in needle]
    for offset in range(len(haystack) - span + 1):
        if all(haystack[offset + i].lower() == folded[i] for i in range(span)):
            return offset
    return -1
