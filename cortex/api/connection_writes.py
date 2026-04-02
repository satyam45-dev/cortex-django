"""PUT /api/connections/{source}/writes — turning writes on or off for one source.

Separate from connecting, which grants read and nothing else: write capability
comes only from this call, one source at a time, from the account's owner.
Enabling is checked against the credential first; disabling is unconditional,
because revoking permission must never depend on an upstream being reachable.
"""

from __future__ import annotations

import logging

from django.http import HttpRequest

from cortex.agent.prompt import MODE_DEMO
from cortex.api.actions import require_human
from cortex.api.body import decode_json
from cortex.api.connections import ConnectionsInfo, connections_overview
from cortex.api.errors import ApiError, BadRequest, Conflict, NotFound
from cortex.api.router import api
from cortex.connections import (
    NoConnectionError,
    build_connection_service,
    mode,
    valid_source,
)
from cortex.connections.registry import build_registry_builder
from cortex.connections.writes import WritesUnavailable

logger = logging.getLogger(__name__)

DEMO_REFUSED = (
    "writes are not available on the demo workspace — it belongs to somebody else. Connect your "
    "own source and switch off the demo workspace first"
)
NO_CONNECTION = "no connection for that source"
UNREACHABLE = "could not confirm this connection can perform writes — try again in a moment"


@api.put(
    "/connections/{source}/writes",
    response={200: ConnectionsInfo},
    exclude_none=True,
    url_name="put_connection_writes",
)
def put_connection_writes(request: HttpRequest, source: str) -> ConnectionsInfo:
    # Same human-only guarantee as approving a write: a token holder who can
    # switch writes on has done most of the work of sending mail as the owner.
    user = require_human(request)
    if not valid_source(source):
        raise BadRequest("unknown source")
    payload = decode_json(request)
    enabled = payload.get("enabled") is True

    service = build_connection_service()
    if enabled:
        infos = service.list(user.id)
        # The second of two independent guards (a demo run also gets a registry
        # with no write tools): the demo workspace is somebody's real account.
        if mode(len(infos), service.use_demo(user.id)) == MODE_DEMO:
            raise Conflict(DEMO_REFUSED)
        # Before the readiness check, which reaches the same answer the slow way:
        # the list is in hand, and an absent credential's readiness is meaningless.
        if not any(info.source == source for info in infos):
            raise NotFound(NO_CONNECTION)

        try:
            build_registry_builder().check_write_readiness(user.id, source)
        except NoConnectionError as exc:
            raise NotFound(NO_CONNECTION) from exc
        except WritesUnavailable as exc:
            # Written for the person reading it, and it names what to do: grant a
            # Jira permission, or reconnect Gmail.
            raise Conflict(str(exc)) from exc
        except Exception as exc:
            # Unreachable right now, which is not the same as unauthorized.
            logger.error(
                "connections: write readiness check failed",
                extra={"source": source, "kind": type(exc).__name__},
            )
            raise ApiError(502, UNREACHABLE) from exc

    try:
        service.set_writes_enabled(user.id, source, enabled)
    except NoConnectionError as exc:
        raise NotFound(NO_CONNECTION) from exc

    logger.info(
        "connection writes toggled",
        extra={"source": source, "enabled": enabled, "user_id": str(user.id)},
    )
    return connections_overview(request, service)
