"""Reading a request body under the transport-level rules every mutating
endpoint shares.

The content-type check is **CSRF defence, not validation**: without it a POST is
a CORS-"simple" request that any page the user happens to be visiting could send
cross-origin with no preflight at all. It is a per-endpoint call rather than
middleware so that a new mutating endpoint that forgets it is visible in its own
handler.
"""

from __future__ import annotations

import json
from typing import Any

from django.core.exceptions import RequestDataTooBig
from django.http import HttpRequest

from cortex.api.errors import BadRequest, PayloadTooLarge, UnsupportedMediaType

# Matches DATA_UPLOAD_MAX_MEMORY_SIZE so Django's guard and this one agree.
MAX_REQUEST_BYTES = 64 * 1024


def require_json(request: HttpRequest) -> None:
    """415 unless the caller declared a JSON body."""
    if request.content_type != "application/json":
        raise UnsupportedMediaType()


def read_body(request: HttpRequest, max_bytes: int = MAX_REQUEST_BYTES) -> bytes:
    try:
        raw = request.body
    except RequestDataTooBig as exc:
        raise PayloadTooLarge() from exc
    if len(raw) > max_bytes:
        raise PayloadTooLarge()
    return raw


def decode_json(request: HttpRequest, max_bytes: int = MAX_REQUEST_BYTES) -> dict[str, Any]:
    """Content type, size cap, then decode — in that order, because each
    rejection has its own status and the first two must be decided before any
    schema could run."""
    require_json(request)
    raw = read_body(request, max_bytes)
    return parse_json_object(raw)


def parse_json_object(raw: bytes) -> dict[str, Any]:
    try:
        decoded = json.loads(raw)
    except (UnicodeDecodeError, ValueError) as exc:
        raise BadRequest("invalid JSON body") from exc
    if not isinstance(decoded, dict):
        raise BadRequest("invalid JSON body")
    return decoded


def text_field(payload: dict[str, Any], name: str) -> str:
    """A trimmed string field, empty when absent or not a string."""
    value = payload.get(name)
    return value.strip() if isinstance(value, str) else ""
