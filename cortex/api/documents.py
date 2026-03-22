"""The Sources view: what has been indexed, and the button that refreshes it.

Ports `internal/api/documents.go`. Neither listing endpoint is user-scoped: the
index is the deployment's, not a user's. The refresh is the admin endpoint's
user-facing sibling — any authenticated user may call it, and what replaces the
admin check is a server-enforced cooldown, because the three upstream APIs are
paginated and rate-limited and a refresh more often than the cooldown buys 429s
upstream rather than freshness.
"""

from __future__ import annotations

import logging
import math
from datetime import datetime
from typing import Any
from uuid import UUID

from django.conf import settings
from django.db.models import Count, F, Max, Q
from django.http import HttpRequest
from django.utils import timezone
from ninja import Schema, Status

from cortex.api.body import require_json
from cortex.api.errors import ApiError, BadRequest, NotFound
from cortex.api.router import api
from cortex.models import Document
from cortex.rag.factory import demo_source_names
from cortex.tasks import get_enqueuer
from cortex.utils.snippet import snippet_around

logger = logging.getLogger(__name__)

DEFAULT_LIMIT = 25
MAX_LIMIT = 100
MAX_OFFSET = 2**31 - 1

NOT_CONFIGURED = "indexing is not configured on this server"


class DocumentRow(Schema):
    """Mirrors `DocumentRow`. `source_timestamp` is `string | null`, so this
    response is deliberately NOT serialised with `exclude_none`."""

    id: UUID
    source: str
    title: str
    url: str
    snippet: str
    source_timestamp: datetime | None


class DocumentsResponse(Schema):
    documents: list[DocumentRow]
    # Per-source counts under the same search, so the tabs and the list agree.
    counts: dict[str, int]
    # When each source's content last CHANGED, as against when a crawl last ran.
    last_indexed: dict[str, datetime]
    last_refreshed: datetime | None


class DocumentDetail(Schema):
    id: UUID
    source: str
    external_id: str
    title: str
    url: str
    content: str
    source_timestamp: datetime | None
    updated_at: datetime


class RefreshResponse(Schema):
    queued: list[str]


@api.post("/documents/refresh", response={202: RefreshResponse}, url_name="refresh_documents")
def refresh_documents(request: HttpRequest) -> Status[RefreshResponse]:
    """Queue a crawl of every configured source, behind the cooldown.

    The content type is checked before the configuration, so the CSRF guard this
    endpoint shares with POST /api/chat answers the same way on every
    deployment — a 503 here would be a browser learning it need not preflight.
    """
    require_json(request)
    sources = demo_source_names()
    if not sources:
        raise ApiError(503, NOT_CONFIGURED)

    enqueuer = get_enqueuer()
    # Measured from when the most recent crawl FINISHED; a crawl already running
    # does not move it, and enqueueing beside one is deduped in the task itself.
    finished_at = enqueuer.newest_finalized_index_job()
    if finished_at is not None:
        cooldown = settings.INDEX_REFRESH_COOLDOWN
        elapsed = timezone.now() - finished_at
        if elapsed < cooldown:
            retry_after = math.ceil((cooldown - elapsed).total_seconds())
            # Both halves are read by the client: the header by anything
            # generic, the body field by the countdown on the button.
            raise ApiError(
                429,
                "refresh_cooldown",
                {"retry_after_seconds": retry_after},
                {"Retry-After": str(retry_after)},
            )

    for source in sources:
        enqueuer.enqueue_index_source(source)
    logger.info("documents: refresh queued", extra={"sources": ", ".join(sources)})
    return Status(202, RefreshResponse(queued=sources))


@api.get("/documents", response={200: DocumentsResponse}, url_name="list_documents")
def list_documents(request: HttpRequest) -> DocumentsResponse:
    source = _source(request.GET.get("source", ""))
    query = request.GET.get("q", "").strip()
    limit = _clamp(request.GET.get("limit", ""), DEFAULT_LIMIT, 1, MAX_LIMIT)
    offset = _clamp(request.GET.get("offset", ""), 0, 0, MAX_OFFSET)

    rows = Document.objects.all()
    if source:
        rows = rows.filter(source=source)
    if query:
        rows = _matching(rows, query)
    page = rows.order_by(F("source_timestamp").desc(nulls_last=True), "id")[offset : offset + limit]

    return DocumentsResponse(
        documents=[
            DocumentRow(
                id=row.id,
                source=row.source,
                title=row.title,
                url=row.url,
                snippet=snippet_around(row.content, query),
                source_timestamp=row.source_timestamp,
            )
            for row in page
        ],
        counts=_counts(query),
        last_indexed=_last_indexed(),
        last_refreshed=_last_refreshed(),
    )


@api.get("/documents/{document_id}", response={200: DocumentDetail}, url_name="get_document")
def get_document(request: HttpRequest, document_id: str) -> DocumentDetail:
    try:
        parsed = UUID(document_id)
    except (AttributeError, TypeError, ValueError) as exc:
        raise BadRequest("document id must be a UUID") from exc
    document = Document.objects.filter(id=parsed).first()
    if document is None:
        raise NotFound("document not found")
    return DocumentDetail(
        id=document.id,
        source=document.source,
        external_id=document.external_id,
        title=document.title,
        url=document.url,
        content=document.content,
        source_timestamp=document.source_timestamp,
        updated_at=document.updated_at,
    )


def _matching(rows: Any, query: str) -> Any:
    """121 documents need no full-text index, and ILIKE keeps the snippet
    windowing in Python where it can be character-safe."""
    return rows.filter(Q(title__icontains=query) | Q(content__icontains=query))


def _counts(query: str) -> dict[str, int]:
    """The counts share the search filter but never the source filter.

    The tabs show what each source holds under the current search, and a tab
    count that zeroes out the moment another tab is selected reads as a data bug.
    A source with no matches is absent from the map, which is in contract.
    """
    rows = Document.objects.all()
    if query:
        rows = _matching(rows, query)
    grouped = rows.values("source").annotate(total=Count("id")).values_list("source", "total")
    return dict(grouped)


def _last_indexed() -> dict[str, datetime]:
    """`updated_at` only moves when the content hash changes, so this is when
    each source last actually said something different."""
    grouped = (
        Document.objects.values("source")
        .annotate(latest=Max("updated_at"))
        .values_list("source", "latest")
    )
    return {source: latest for source, latest in grouped if latest is not None}


def _last_refreshed() -> datetime | None:
    """When the last crawl FINISHED, changed or not — the stamp next to the
    button. Decoration on a listing that already succeeded, so it never fails it."""
    try:
        return get_enqueuer().newest_finalized_index_job()
    except Exception:
        logger.warning("documents: last refreshed lookup failed", exc_info=True)
        return None


def _source(raw: str) -> str:
    value = raw.strip().lower()
    if not value:
        return ""
    configured = demo_source_names()
    if value not in configured:
        raise BadRequest(f"unknown source {value}; expected one of {', '.join(configured)}")
    return value


def _clamp(raw: str, default: int, low: int, high: int) -> int:
    """An unparseable value falls back to the default rather than 400ing: it is
    a listing, and a garbled query string should still show the first page."""
    if not raw.strip():
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return max(low, min(value, high))
