"""The queue boundary."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from cortex.tasks.enqueuer import CeleryEnqueuer, Enqueuer

__all__ = ["CeleryEnqueuer", "Enqueuer", "get_enqueuer", "use_enqueuer"]

_default: Enqueuer | None = None
_override: Enqueuer | None = None


def get_enqueuer() -> Enqueuer:
    """Resolve the process-wide enqueuer, building it once."""
    global _default
    if _override is not None:
        return _override
    if _default is None:
        _default = CeleryEnqueuer()
    return _default


@contextmanager
def use_enqueuer(enqueuer: Enqueuer) -> Iterator[Enqueuer]:
    """Substitute an enqueuer for the duration of a block."""
    global _override
    previous = _override
    _override = enqueuer
    try:
        yield enqueuer
    finally:
        _override = previous
