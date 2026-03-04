"""The queue boundary.

`get_enqueuer()` is the one place an `Enqueuer` is resolved, and the Celery
implementation is imported inside it rather than at module scope. That import
placement is the whole point of the package: **the API layer must never import
Celery**, exactly as the Go API never imports River, so that a handler test runs
with no broker, no worker and no queue configuration at all.
"""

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
    """Substitute an enqueuer for the duration of a block.

    An explicit seam rather than monkeypatching a handler's imported name: the
    handler resolves through `get_enqueuer()` on every request, so the override
    works no matter which module did the importing, and it is restored even when
    the block raises.
    """
    global _override
    previous = _override
    _override = enqueuer
    try:
        yield enqueuer
    finally:
        _override = previous
