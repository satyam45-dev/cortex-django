"""PUT /api/connections/{source}/writes — turning writes on or off for one source.

A separate endpoint from connecting, deliberately, and the sequence matters:
connecting a source gives Cortex the ability to read it, and nothing else. The
ability to change somebody's Jira or send mail as them is granted by this call
and only this call, one source at a time, by the person whose account it is.

Enabling is checked against the credential first, so a user is never told writes
are on for a connection that cannot perform them. Disabling is unconditional:
revoking permission must never depend on an upstream system being reachable.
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
    # Granting write capability is part of the same human-only guarantee as
    # approving a write: a token holder who could switch writes on has done most
    # of the work of sending mail as the owner.
    user = require_human(request)
    if not valid_source(source):
        raise BadRequest("unknown source")
    payload = decode_json(request)
    enabled = payload.get("enabled") is True

    service = build_connection_service()
    if enabled:
        infos = service.list(user.id)
        # The second of two independent guards, not the only one: a demo-mode run
        # is handed the shared demo registry, which contains no write tool
        # whatsoever. The demo workspace is a real Jira site and a real mailbox
        # belonging to a real person, and a signed-in stranger must not be able
        # to propose a write against it, let alone execute one.
        if mode(len(infos), service.use_demo(user.id)) == MODE_DEMO:
            raise Conflict(DEMO_REFUSED)
        # Asked before the readiness check, which would reach the same answer:
        # the list is already in hand, and asking whether an absent credential
        # can write is a question with no meaning.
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
