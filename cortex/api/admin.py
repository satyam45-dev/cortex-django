"""POST /api/admin/index — queue a reindex of the vector store.

Ports `internal/api/admin.go`. Queued rather than performed: a full crawl of
three sources makes thousands of API calls and takes minutes, which is not
something to do inside an HTTP request. `make index` is a curl at this endpoint.

The user-facing path to a reindex is POST /api/documents/refresh, which carries
a cooldown instead of an admin check.
"""

from __future__ import annotations

import logging

from django.http import HttpRequest
from ninja import Schema, Status

from cortex.api.auth import require_admin
from cortex.api.body import parse_json_object, read_body, require_json
from cortex.api.errors import ApiError, BadRequest
from cortex.api.router import api
from cortex.rag.factory import demo_source_names
from cortex.tasks import get_enqueuer

logger = logging.getLogger(__name__)

# The body is genuinely optional and never large.
MAX_BODY_BYTES = 4 * 1024

NOT_CONFIGURED = "indexing is not configured on this server"


class IndexResponse(Schema):
    queued: list[str]


@api.post("/admin/index", response={202: IndexResponse}, url_name="admin_index")
def admin_index(request: HttpRequest) -> Status[IndexResponse]:
    require_admin(request)

    # Checked unconditionally and before anything is queued, NOT inside the body
    # decode: `make index` and every CSRF payload send no body at all, so a check
    # behind an "empty body returns early" branch never runs on the primary path.
    #
    # It is what keeps this POST out of the CORS-"simple" set, so a browser must
    # preflight it. Without it, any page a developer visits while `make dev` runs
    # can auto-submit a bodyless form at localhost and queue three paid crawls —
    # and ALLOWED_HOSTS does not help, because the browser sends Host: localhost.
    require_json(request)

    configured = demo_source_names()
    if not configured:
        raise ApiError(503, NOT_CONFIGURED)

    requested = _requested_source(request)
    sources = configured
    if requested:
        if requested not in configured:
            raise BadRequest(f"unknown source {requested}; expected one of {', '.join(configured)}")
        sources = [requested]

    enqueuer = get_enqueuer()
    queued: list[str] = []
    try:
        for source in sources:
            enqueuer.enqueue_index_source(source)
            queued.append(source)
    except Exception as exc:
        logger.error("admin: failed to queue indexing", extra={"queued": ", ".join(queued)})
        # Partial success is reported as failure rather than hidden: a 202
        # listing two of three sources reads as "done" to a script.
        raise ApiError(500, "failed to queue indexing") from exc

    logger.info("admin: queued indexing", extra={"sources": ", ".join(queued)})
    return Status(202, IndexResponse(queued=queued))


def _requested_source(request: HttpRequest) -> str:
    """The optional `source`. A bare POST sends no body and `make index` sends
    `{}`, so an empty request is the common case rather than an error."""
    raw = read_body(request, MAX_BODY_BYTES)
    if not raw.strip():
        return ""
    payload = parse_json_object(raw)
    unknown = set(payload) - {"source"}
    if unknown:
        raise BadRequest("invalid JSON body")
    value = payload.get("source")
    return value.strip().lower() if isinstance(value, str) else ""
