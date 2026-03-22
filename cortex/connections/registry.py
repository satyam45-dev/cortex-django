"""Each run's tool registry, built from the run owner's source connections.

Ports `internal/connections/registry.go`. The rule the whole feature turns on is
here: **demo mode is all-or-nothing**. Zero connections plus the demo toggle gets
the full demo registry; ANY connection gets ONLY the user's connected sources —
no demo clients and, crucially, no knowledge-base tool, because the indexed
corpus IS the demo workspace and offering it to someone answering from their own
Jira would let demo content into an answer about their real data.
"""

from __future__ import annotations

import logging
from uuid import UUID

from cortex.agent.orchestrator import NoUsableSources
from cortex.agent.prompt import MODE_DEMO, MODE_USER, Sources
from cortex.connections.gmail import build_client, build_token_source
from cortex.connections.service import (
    MODE_NONE,
    SOURCE_GMAIL,
    SOURCE_JIRA,
    SOURCE_NOTION,
    STATUS_ERROR,
    ConnectionService,
    GmailCredentials,
    Info,
    JiraCredentials,
    NoConnectionError,
    NotionCredentials,
    build_connection_service,
    mode,
    validate_jira_base_url,
)
from cortex.keys.cipher import UnusableCredentials
from cortex.tools import Registry, Tool
from cortex.tools.gmail import OAuthError, Token
from cortex.tools.gmail import new_tools as gmail_tools
from cortex.tools.jira import JiraClient
from cortex.tools.jira import new_tools as jira_tools
from cortex.tools.notion import NotionClient
from cortex.tools.notion import new_tools as notion_tools

logger = logging.getLogger(__name__)

UNDECRYPTABLE = "stored credentials could not be decrypted — reconnect the source"


class NoSourcesConnected(Exception):
    """The account has nothing to search: no connections, and either no demo
    workspace or the demo not asked for.

    Deliberately distinct from `NoUsableSources`, which means the user HAS
    sources and every one is broken. This is a run that should never start — the
    chat handler turns it into the conflict that routes them to Connections, and
    no run row is created.
    """


class RegistryBuilder:
    """Resolves one run's tools: decrypt → construct clients → discard."""

    def __init__(self, service: ConnectionService, demo: Registry | None) -> None:
        # A None demo registry is legal: it means the deployment has no demo
        # workspace, so demo mode is simply unreachable.
        self._service = service
        self._demo = demo

    def for_user(self, user_id: UUID) -> tuple[Registry, Sources]:
        infos = self._service.list(user_id)
        resolved = mode(len(infos), self._service.use_demo(user_id))

        if resolved == MODE_DEMO:
            if self._demo is None:
                # Say so rather than answering from an empty registry, which
                # would produce a confident answer drawn from nothing.
                raise NoSourcesConnected("this deployment has no demo workspace")
            # The same instance every demo run gets, so the per-upstream pacing
            # state stays shared.
            return self._demo, Sources(mode=MODE_DEMO)
        if resolved == MODE_NONE:
            raise NoSourcesConnected("connections: no sources connected")

        tools: list[Tool] = []
        connected: list[str] = []
        for info in infos:
            if info.status == STATUS_ERROR:
                # Already marked; stays out until reconnected.
                continue
            built = self._build_source(user_id, info)
            if built is None:
                continue
            tools.extend(built)
            connected.append(info.source)

        # The listing is ordered by source, so this already is.
        sources = Sources(mode=MODE_USER, connected=tuple(connected))
        registry = Registry(*tools)
        if not connected:
            raise NoUsableSources(
                f"connections: every connection for user {user_id} is errored", registry, sources
            )
        return registry, sources

    def _build_source(self, user_id: UUID, info: Info) -> list[Tool] | None:
        """One connection's tools, or None when it is permanently broken.

        Failures are classified three ways: permanent (marked and dropped, never
        replaced by demo data), transient (raised, so the task retries), and a
        race with a delete (dropped silently — there is nothing to mark).
        """
        try:
            if info.source == SOURCE_JIRA:
                return self._jira(user_id)
            if info.source == SOURCE_NOTION:
                return self._notion(user_id)
            if info.source == SOURCE_GMAIL:
                return self._gmail(user_id)
            raise _Broken(f"unknown source {info.source!r}")
        except _Vanished:
            return None
        except _Broken as exc:
            logger.warning(
                "connections: dropping errored source from run",
                extra={"user_id": str(user_id), "source": info.source, "reason": str(exc)},
            )
            self._service.mark_error(user_id, info.source, str(exc))
            return None

    def _jira(self, user_id: UUID) -> list[Tool]:
        credentials = self._load(user_id, SOURCE_JIRA, JiraCredentials)
        try:
            # Re-vetted at construction, not only at paste time, so a stored URL
            # that predates the paste check cannot point a run at an internal host.
            base_url = validate_jira_base_url(credentials.base_url)
            # No project pin: JIRA_PROJECTS protects the shared demo workspace's
            # crawl, and a user's own site is theirs to search.
            client = JiraClient(
                base_url=base_url, email=credentials.email, api_token=credentials.api_token
            )
        except ValueError as exc:
            raise _Broken(str(exc)) from exc
        return list(jira_tools(client))

    def _notion(self, user_id: UUID) -> list[Tool]:
        credentials = self._load(user_id, SOURCE_NOTION, NotionCredentials)
        try:
            client = NotionClient(token=credentials.token)
        except ValueError as exc:
            raise _Broken(str(exc)) from exc
        return list(notion_tools(client))

    def _gmail(self, user_id: UUID) -> list[Tool]:
        credentials = self._load(user_id, SOURCE_GMAIL, GmailCredentials)
        try:
            source = build_token_source(Token(refresh_token=credentials.refresh_token))
            # Eager refresh, one round trip: a revoked token is discovered HERE,
            # where the connection can still be marked, rather than mid-run.
            source.access_token()
        except ValueError as exc:
            raise _Broken(str(exc)) from exc
        except OAuthError as exc:
            # A Google hiccup must not flash "reconnect" at the user, so only a
            # permanent refusal marks the row; the rest retries the run.
            if not exc.permanent():
                raise
            # Carries Google's code and description, never the token.
            raise _Broken(str(exc)) from exc
        return list(gmail_tools(build_client(source)))

    def _load[C: (JiraCredentials, NotionCredentials, GmailCredentials)](
        self, user_id: UUID, source: str, cls: type[C]
    ) -> C:
        try:
            return self._service.load(user_id, source, cls)
        except NoConnectionError as exc:
            raise _Vanished from exc
        except UnusableCredentials as exc:
            raise _Broken(UNDECRYPTABLE) from exc


class _Broken(Exception):
    """This credential will not work again without the user reconnecting, and
    the message is safe to store on the row and show on the card."""


class _Vanished(Exception):
    """The connection was deleted between the listing and the load."""


_builder: RegistryBuilder | None = None


def build_registry_builder() -> RegistryBuilder:
    """The process-wide builder, built once.

    Cached because the demo registry it holds carries per-upstream pacing state,
    and rebuilding it per run would reset the throttle it exists to enforce.
    """
    global _builder
    if _builder is None:
        from cortex.tools.registry import build_demo_registry

        service = build_connection_service()
        _builder = RegistryBuilder(
            service, build_demo_registry() if service.demo_available() else None
        )
    return _builder
