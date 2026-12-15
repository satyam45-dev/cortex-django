"""The Atlassian and Notion OAuth apps behind one-click "Connect Jira/Notion"."""

from __future__ import annotations

import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote
from uuid import UUID

import httpx
from django.conf import settings

from cortex.auth.oauth import NoRefreshTokenError, OAuthError, parse_oauth_error
from cortex.tools.notion.client import API_VERSION as NOTION_API_VERSION

ATLASSIAN_AUTH_URL = "https://auth.atlassian.com/authorize"
ATLASSIAN_TOKEN_URL = "https://auth.atlassian.com/oauth/token"
ATLASSIAN_API_URL = "https://api.atlassian.com"
# One consent for everything: Atlassian grants are per app, not incremental, so
# write:jira-work is asked up front; writes still start off.
ATLASSIAN_SCOPES = ("read:jira-work", "read:jira-user", "write:jira-work", "offline_access")

NOTION_AUTH_URL = "https://api.notion.com/v1/oauth/authorize"
NOTION_TOKEN_URL = "https://api.notion.com/v1/oauth/token"

TIMEOUT = 15.0


def atlassian_configured() -> bool:
    return bool(settings.ATLASSIAN_OAUTH_CLIENT_ID and settings.ATLASSIAN_OAUTH_CLIENT_SECRET)


def notion_configured() -> bool:
    return bool(settings.NOTION_OAUTH_CLIENT_ID and settings.NOTION_OAUTH_CLIENT_SECRET)


def _post(url: str, body: Mapping[str, str], **kwargs: Any) -> dict[str, Any]:
    """POST a JSON body to a token endpoint; OAuthError on refusal."""
    response = httpx.post(url, json=dict(body), timeout=TIMEOUT, **kwargs)
    if response.status_code // 100 != 2:
        raise parse_oauth_error(response.status_code, response.content)
    decoded = response.json()
    if not isinstance(decoded, dict) or not decoded.get("access_token"):
        raise OAuthError(response.status_code, "invalid_response", "no access token returned")
    return decoded


# ------------------------------------------------------------- Atlassian --


@dataclass(frozen=True)
class AtlassianToken:
    access_token: str
    refresh_token: str
    expires_in: int


def _atlassian(body: dict[str, str]) -> AtlassianToken:
    raw = _post(
        ATLASSIAN_TOKEN_URL,
        {
            **body,
            "client_id": str(settings.ATLASSIAN_OAUTH_CLIENT_ID),
            "client_secret": str(settings.ATLASSIAN_OAUTH_CLIENT_SECRET),
        },
    )
    expires = raw.get("expires_in")
    return AtlassianToken(
        access_token=str(raw["access_token"]),
        refresh_token=str(raw.get("refresh_token") or ""),
        expires_in=expires if isinstance(expires, int) else 0,
    )


def atlassian_exchange(code: str, redirect_uri: str) -> AtlassianToken:
    """An hour-long access token without a refresh token is not a connection."""
    token = _atlassian(
        {"grant_type": "authorization_code", "code": code, "redirect_uri": redirect_uri}
    )
    if not token.refresh_token:
        raise NoRefreshTokenError()
    return token


def atlassian_refresh(refresh_token: str) -> AtlassianToken:
    """Atlassian rotates refresh tokens; the caller stores the new one."""
    return _atlassian({"grant_type": "refresh_token", "refresh_token": refresh_token})


def jira_api_base(cloud_id: str) -> str:
    return f"{ATLASSIAN_API_URL}/ex/jira/{quote(cloud_id, safe='')}"


@dataclass(frozen=True)
class JiraSite:
    cloud_id: str
    url: str
    name: str


class NoJiraSiteError(Exception):
    """The consent granted no Jira site (no Jira, or a Confluence-only site)."""


def jira_site(access_token: str) -> JiraSite:
    """The site granted on the consent screen."""
    response = httpx.get(
        f"{ATLASSIAN_API_URL}/oauth/token/accessible-resources",
        headers={"Authorization": f"Bearer {access_token}"},
        timeout=TIMEOUT,
    )
    response.raise_for_status()
    for resource in response.json() or []:
        if (
            isinstance(resource, dict)
            and resource.get("id")
            and "read:jira-work" in (resource.get("scopes") or [])
        ):
            return JiraSite(
                cloud_id=str(resource["id"]),
                url=str(resource.get("url") or ""),
                name=str(resource.get("name") or ""),
            )
    raise NoJiraSiteError("atlassian: the consent granted access to no Jira site")


class AtlassianTokens:
    """A run's current Jira access token, refreshed and rotated under a lock so
    parallel tool calls don't race on one rotation."""

    def __init__(self, user_id: UUID, refresh_token: str) -> None:
        self._user_id = user_id
        self._refresh = refresh_token
        self._access = ""
        self._expiry = 0.0
        self._lock = threading.Lock()

    def access_token(self) -> str:
        """A token good for at least another minute."""
        from cortex.connections.service import build_connection_service

        with self._lock:
            if self._access and self._expiry - time.monotonic() > 60:
                return self._access
            token = atlassian_refresh(self._refresh)
            self._access = token.access_token
            self._expiry = time.monotonic() + token.expires_in
            if token.refresh_token and token.refresh_token != self._refresh:
                old, self._refresh = self._refresh, token.refresh_token
                # Not fatal now, but the connection dies once the old token's
                # grace period ends.
                build_connection_service().rotate_jira_refresh_token(
                    self._user_id, old, token.refresh_token
                )
            return self._access


# ---------------------------------------------------------------- Notion --


@dataclass(frozen=True)
class NotionGrant:
    access_token: str
    refresh_token: str
    workspace_name: str


def notion_exchange(code: str, redirect_uri: str) -> NotionGrant:
    """Notion takes the client credentials as Basic auth and a JSON body."""
    raw = _post(
        NOTION_TOKEN_URL,
        {"grant_type": "authorization_code", "code": code, "redirect_uri": redirect_uri},
        auth=(str(settings.NOTION_OAUTH_CLIENT_ID), str(settings.NOTION_OAUTH_CLIENT_SECRET)),
        headers={"Notion-Version": NOTION_API_VERSION},
    )
    return NotionGrant(
        access_token=str(raw["access_token"]),
        refresh_token=str(raw.get("refresh_token") or ""),
        workspace_name=str(raw.get("workspace_name") or ""),
    )
