"""Rendering an embedding in pgvector's text form.

Ports `internal/rag/vector.go`. Embeddings reach Postgres as text and are cast in
SQL. The alternative is registering pgvector's binary codec on every connection
the search might run on; one cast per row, on a path already dominated by an HTTP
call to the embedding API, is not worth that wiring.
"""

from __future__ import annotations

import math
import struct
from collections.abc import Sequence

# 9 significant digits always round-trips a float32, so the search below it is
# for the SHORTEST form that does.
_MAX_SIGNIFICANT_DIGITS = 9


def format_vector(values: Sequence[float]) -> str:
    """Emit `[v1,v2,…]` using the shortest decimal that round-trips a float32.

    A 1536-dimension vector is sent once per chunk, and the difference between
    shortest-form and a fixed precision is tens of kilobytes per document.
    """
    return "[" + ",".join(_shortest(value) for value in values) + "]"


def _shortest(value: float) -> str:
    single = _as_float32(value)
    for digits in range(1, _MAX_SIGNIFICANT_DIGITS):
        text = f"{single:.{digits}g}"
        if _as_float32(float(text)) == single:
            return text
    return f"{single:.{_MAX_SIGNIFICANT_DIGITS}g}"


def _as_float32(value: float) -> float:
    """Round to float32, which is what the column stores. A magnitude past the
    float32 range saturates rather than raising — pgvector would reject it, and
    an embedding never reaches it."""
    try:
        return float(struct.unpack("<f", struct.pack("<f", value))[0])
    except OverflowError:
        return math.inf if value > 0 else -math.inf
