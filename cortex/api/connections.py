"""The Connections page's endpoints.

Ports `internal/api/connections.go`. Every paste flow makes exactly one live
call before anything is stored, and a rejection comes back carrying the
provider's OWN words: they describe the user's own token, so they are safe to
return and are the only wording that actually tells them what to fix. They are
deliberately not logged — the surrounding body of a 401 can carry the credential.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any

import httpx
from django.http import HttpRequest, HttpResponse
from ninja import Schema

from cortex.api.auth import current_user
from cortex.api.body import decode_json, text_field
from cortex.api.errors import ApiError, NotFound
from cortex.api.router import api
from cortex.connections import (
    SOURCE_GMAIL,
    SOURCE_JIRA,
    SOURCE_NOTION,
    SOURCES,
    ConnectionService,
    JiraCredentials,
    NoConnectionError,
    NotionCredentials,
    build_connection_service,
    mode,
    valid_source,
    validate_jira_base_url,
)
from cortex.connections.service import STATUS_ERROR
from cortex.tools.jira import JiraAPIError, JiraClient
from cortex.tools.notion import NotionAPIError, NotionClient

logger = logging.getLogger(__name__)

# Bounds the one live call a paste flow makes: a hung provider should fail the
# request, not hold it open.
VALIDATE_TIMEOUT = 15.0

# A person is watching a form field, so the transport's bulk retry budget is cut
# right back: one more attempt, promptly, and then an answer. Negative disables pacing.
VALIDATE_MAX_RETRIES = 1
VALIDATE_RETRY_DELAY = 1.0
VALIDATE_MIN_INTERVAL = -1.0

JIRA_UNREACHABLE = (
    "could not reach your Jira site to validate the token — check the URL and try again"
)
NOTION_UNREACHABLE = "could not reach Notion to validate the token — try again"


class ConnectionSourceStatus(Schema):
    """Mirrors `ConnectionSourceStatus`. An absent source carries only `status`
    and `writes_enabled`; the rest are omitted by `exclude_none`."""

    status: str
    identity: dict[str, str] | None = None
    updated_at: datetime | None = None
    last_error: str | None = None
    # Required, and always false for an absent source: a read connection never
    # becomes a write connection without somebody asking.
    writes_enabled: bool = False


class ConnectionsInfo(Schema):
    """Mirrors `ConnectionsInfo`. All three source keys are always present."""

    mode: str
    use_demo_workspace: bool
    sources: dict[str, ConnectionSourceStatus]
    # Whether this deployment has a demo workspace at all: one without it must
    # not advertise a mode it cannot enter.
    demo_available: bool
    demo_sources: list[str] | None = None


@api.get("/connections", response={200: ConnectionsInfo}, exclude_none=True, url_name="connections")
def get_connections(request: HttpRequest) -> ConnectionsInfo:
    return connections_overview(request)


@api.put(
    "/connections/mode",
    response={200: ConnectionsInfo},
    exclude_none=True,
    url_name="put_connections_mode",
)
def put_connections_mode(request: HttpRequest) -> ConnectionsInfo:
    """Flip the "Use demo workspace" toggle, answering with the whole overview so
    the page can re-render without a second request.

    Registered before `/connections/{source}`: Django resolves in registration
    order, so the parameterised route would otherwise read "mode" as a source.
    """
    user = current_user(request)
    payload = decode_json(request)
    service = build_connection_service()
    service.set_use_demo(user.id, payload.get("use_demo_workspace") is True)
    return connections_overview(request, service)


@api.put(
    "/connections/{source}",
    response={200: ConnectionSourceStatus},
    exclude_none=True,
    url_name="put_connection",
)
def put_connection(request: HttpRequest, source: str) -> ConnectionSourceStatus:
    """The two paste flows, on one parameterised route.

    One route rather than `/connections/jira` and `/connections/notion`, because
    Django resolves by path before method: a concrete path registered beside
    `DELETE /connections/{source}` wins the match and answers 405 to the delete.
    Gmail is not here — it is connected through a consent screen, not a paste.
    """
    payload = decode_json(request)
    if source == SOURCE_JIRA:
        return _connect_jira(request, payload)
    if source == SOURCE_NOTION:
        return _connect_notion(request, payload)
    raise NotFound("unknown source")


def _connect_jira(request: HttpRequest, payload: dict[str, Any]) -> ConnectionSourceStatus:
    """Validate a pasted Jira token with one live call to /myself, then store it
    encrypted. Nothing is stored on a validation failure."""
    user = current_user(request)
    try:
        base_url = validate_jira_base_url(text_field(payload, "base_url"))
    except ValueError as exc:
        raise ApiError(422, str(exc)) from exc
    email = text_field(payload, "email")
    api_token = text_field(payload, "api_token")
    if not email or not api_token:
        raise ApiError(422, "email and api_token are required")

    client = JiraClient(
        base_url=base_url,
        email=email,
        api_token=api_token,
        http_client=httpx.Client(timeout=VALIDATE_TIMEOUT),
        max_retries=VALIDATE_MAX_RETRIES,
        min_interval=VALIDATE_MIN_INTERVAL,
        max_retry_delay=VALIDATE_RETRY_DELAY,
    )
    try:
        account = client.myself()
    except JiraAPIError as exc:
        # Atlassian's own words about the user's own token.
        raise ApiError(422, str(exc)) from exc
    except Exception as exc:
        logger.error("connections: jira validation call failed", extra={"kind": type(exc).__name__})
        raise ApiError(502, JIRA_UNREACHABLE) from exc

    identity = {
        "site_url": base_url,
        "account_name": account.display_name,
        "email": account.email,
    }
    credentials = JiraCredentials(base_url=base_url, email=email, api_token=api_token)
    build_connection_service().save(user.id, SOURCE_JIRA, credentials, identity)
    return _connected(identity)


def _connect_notion(request: HttpRequest, payload: dict[str, Any]) -> ConnectionSourceStatus:
    """The same contract as the Jira flow: one live call, 422 with Notion's own
    reason, nothing stored on failure."""
    user = current_user(request)
    token = text_field(payload, "token")
    if not token:
        raise ApiError(422, "token is required")

    client = NotionClient(
        token=token,
        http_client=httpx.Client(timeout=VALIDATE_TIMEOUT),
        max_retries=VALIDATE_MAX_RETRIES,
        min_interval=VALIDATE_MIN_INTERVAL,
        max_retry_delay=VALIDATE_RETRY_DELAY,
    )
    try:
        bot = client.current_bot()
    except NotionAPIError as exc:
        raise ApiError(422, str(exc)) from exc
    except Exception as exc:
        logger.error(
            "connections: notion validation call failed", extra={"kind": type(exc).__name__}
        )
        raise ApiError(502, NOTION_UNREACHABLE) from exc

    identity = {"bot_name": bot.name, "workspace_name": bot.workspace_name}
    build_connection_service().save(
        user.id, SOURCE_NOTION, NotionCredentials(token=token), identity
    )
    return _connected(identity)


@api.delete("/connections/{source}", url_name="delete_connection")
def delete_connection(request: HttpRequest, source: str) -> HttpResponse:
    user = current_user(request)
    # A name outside the three is a 404 rather than a 400, which also keeps
    # /connections/mode unreachable through this route.
    if not valid_source(source):
        raise NotFound("unknown source")
    try:
        build_connection_service().delete(user.id, source)
    except NoConnectionError as exc:
        raise NotFound("no connection on file") from exc
    return HttpResponse(status=204)


def connections_overview(
    request: HttpRequest, service: ConnectionService | None = None
) -> ConnectionsInfo:
    user = current_user(request)
    service = service or build_connection_service()
    infos = service.list(user.id)
    use_demo = service.use_demo(user.id)

    sources = {
        name: ConnectionSourceStatus(status="absent", writes_enabled=False)
        for name in (SOURCE_JIRA, SOURCE_NOTION, SOURCE_GMAIL)
    }
    for info in infos:
        sources[info.source] = ConnectionSourceStatus(
            status="error" if info.status == STATUS_ERROR else "connected",
            identity=info.identity,
            updated_at=info.updated_at,
            last_error=info.last_error or None,
            writes_enabled=info.writes_enabled,
        )
    available = service.demo_available()
    return ConnectionsInfo(
        mode=mode(len(infos), use_demo),
        use_demo_workspace=use_demo,
        sources={name: sources[name] for name in SOURCES},
        demo_available=available,
        demo_sources=service.demo_sources() if available else None,
    )


def _connected(identity: dict[str, str]) -> ConnectionSourceStatus:
    """The paste flows' 200.

    It reproduces the Go shape deliberately, `writes_enabled: false` and no
    `updated_at` included, even though the stored row may have writes enabled —
    the contract is fixed, and the page refetches the overview straight after.
    """
    return ConnectionSourceStatus(status="connected", identity=identity, writes_enabled=False)
