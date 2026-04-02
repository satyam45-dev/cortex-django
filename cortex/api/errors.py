"""The error contract.

Every non-2xx body is `{"error": "..."}` and nothing else. The frontend reads
`body.error` on every failure and routes on two of the strings
(`llm_key_required`, `no_sources_connected`), so a different shape is not a worse
message — it is a client that navigates nowhere.
"""

from __future__ import annotations

from typing import Any


class ApiError(Exception):
    """An error with an HTTP status and a message safe to show a user.

    `extra` carries the few fields that ride alongside `error` — today only
    `retry_after_seconds` on the Sources cooldown 429 — and `headers` the few
    that ride on the response itself, today only its `Retry-After`.
    """

    def __init__(
        self,
        status: int,
        message: str,
        extra: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.message = message
        self.extra = extra or {}
        self.headers = headers or {}


class BadRequest(ApiError):
    def __init__(self, message: str) -> None:
        super().__init__(400, message)


class NotFound(ApiError):
    def __init__(self, message: str) -> None:
        super().__init__(404, message)


class Conflict(ApiError):
    def __init__(self, message: str) -> None:
        super().__init__(409, message)


class UnsupportedMediaType(ApiError):
    def __init__(self, message: str = "content-type must be application/json") -> None:
        super().__init__(415, message)


class PayloadTooLarge(ApiError):
    def __init__(self, message: str = "request body too large") -> None:
        super().__init__(413, message)
