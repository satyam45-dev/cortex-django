"""GET /api/runs/{id}/events — the live Server-Sent Events stream.

Ports `internal/api/events.go`. The worker is already writing every step of a run
to `run_events`; this handler replays that table to the browser as it grows.

**Polling the table** — rather than LISTEN/NOTIFY or an in-process channel — is a
deliberate trade: the events are durable rows either way, a 400 ms poll is
invisible next to multi-second LLM calls, and the handler works identically for a
run executing in another process's worker.

This is the one async view in the system, and it is why the stack is ASGI. Every
ORM call inside the generator uses the async API or `sync_to_async`: a
synchronous one would raise `SynchronousOnlyOperation`.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator
from uuid import UUID

from asgiref.sync import sync_to_async
from django.http import HttpRequest, HttpResponseBase, StreamingHttpResponse

from cortex.agent.events import RUN_FAILED, RUN_FINISHED, RUN_PAUSED
from cortex.api.auth import current_user
from cortex.api.errors import BadRequest, NotFound
from cortex.api.router import api
from cortex.models import AgentRun, RunEvent

logger = logging.getLogger(__name__)

# Module-level names rather than settings: tests shorten them, nobody tunes them
# in production.
SSE_POLL_INTERVAL = 0.4
SSE_HEARTBEAT_INTERVAL = 15.0
SSE_MAX_STREAM_AGE = 300.0

# A terminal event means the transcript is complete; the browser switches to the
# trace endpoint.
CLOSING_EVENTS = frozenset({RUN_FINISHED, RUN_FAILED, RUN_PAUSED})

# `awaiting_approval` counts as settled even though the run is very much not
# finished: nothing further is written until a person decides, and that can take
# hours — far longer than SSE_MAX_STREAM_AGE. So a paused run drains and closes,
# the browser keeps its approval cards, and it opens a fresh stream on a decision.
SETTLED_STATUSES = frozenset({"completed", "failed", "awaiting_approval"})


def render_event(seq: int, event_type: str, payload: str) -> bytes:
    """One `run_events` row in the SSE wire format.

    Each data line is prefixed separately. The payload is JSON and JSON never
    contains a raw newline, but the format must stay correct even if that
    assumption breaks: a stray newline inside a data field desynchronizes every
    event after it.
    """
    lines = [f"id: {seq}", f"event: {event_type}"]
    lines.extend(f"data: {line}" for line in payload.split("\n"))
    return ("\n".join(lines) + "\n\n").encode()


def last_event_id(request: HttpRequest) -> int:
    """The seq the client saw last, from the header `EventSource` sends on
    reconnect. Zero — start from the beginning — for a first connect or an
    unparseable value, so first attach and resume are the same query."""
    raw = request.headers.get("Last-Event-ID", "").strip()
    try:
        seq = int(raw)
    except ValueError:
        return 0
    return seq if seq >= 0 else 0


@api.get("/runs/{run_id}/events", url_name="get_run_events")
async def run_events_stream(request: HttpRequest, run_id: str) -> HttpResponseBase:
    try:
        parsed = UUID(run_id)
    except (AttributeError, TypeError, ValueError) as exc:
        raise BadRequest("run id must be a UUID") from exc

    user = await sync_to_async(current_user)(request)

    # Ownership BEFORE any SSE header is written: the stream exposes the full
    # transcript, so an unknown or foreign run must 404 as a plain JSON error
    # while that is still possible.
    run = await AgentRun.objects.filter(id=parsed, conversation__user=user).afirst()
    if run is None:
        raise NotFound("run not found")

    response = StreamingHttpResponse(
        _events(parsed, last_event_id(request), run.status in SETTLED_STATUSES),
        content_type="text/event-stream",
    )
    response.headers["Cache-Control"] = "no-cache"
    # Tells nginx-style proxies not to buffer the stream; harmless elsewhere.
    response.headers["X-Accel-Buffering"] = "no"
    return response


async def _events(run_id: UUID, last_seq: int, settled: bool) -> AsyncIterator[bytes]:
    """Replay `run_events` from `last_seq`, then poll until the run ends.

    A terminal run can gain no more events — the terminal event and the status
    commit in one transaction, and the claim refuses to restart a terminal run —
    so the stream drains what exists and closes. Without that, a reconnect that
    had already seen the terminal event would idle against a finished run until
    the five-minute cap.
    """
    started = time.monotonic()
    last_beat = started
    try:
        while True:
            rows = RunEvent.objects.filter(agent_run_id=run_id, seq__gt=last_seq).order_by("seq")
            async for event in rows.aiterator():
                yield render_event(event.seq, event.type, json.dumps(event.payload))
                last_seq = event.seq
                if event.type in CLOSING_EVENTS:
                    return
            if settled:
                return

            now = time.monotonic()
            # The cap is on the stream, not the run: a client that still cares
            # reconnects with Last-Event-ID.
            if now - started >= SSE_MAX_STREAM_AGE:
                return
            if now - last_beat >= SSE_HEARTBEAT_INTERVAL:
                last_beat = now
                # A comment line: ignored by EventSource, but traffic on the wire.
                yield b": hb\n\n"
            await asyncio.sleep(SSE_POLL_INTERVAL)
    except asyncio.CancelledError:
        # The client disconnected. Returning closes the stream; re-raising would
        # surface as an unhandled task exception on every closed tab.
        logger.debug("events: stream cancelled", extra={"run_id": str(run_id)})
        return
