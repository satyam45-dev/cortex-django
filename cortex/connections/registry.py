"""Each run's tool registry, built from the run owner's source connections."""

from __future__ import annotations

import logging
from typing import Any
from uuid import UUID

import httpx
from django.conf import settings

from cortex.actions import ActionRegistry
from cortex.agent.orchestrator import NoUsableSources
from cortex.agent.prompt import MODE_DEMO, MODE_USER, Sources
from cortex.auth.oauth import OAuthError as AuthOAuthError
from cortex.connections.gmail import build_client, build_token_source
from cortex.connections.oauthapps import AtlassianTokens, atlassian_configured, jira_api_base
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
    gmail_can_draft,
    gmail_can_send,
    mode,
    validate_jira_base_url,
)
from cortex.connections.writes import SourceClients, WritesUnavailable
from cortex.keys.cipher import UnusableCredentials
from cortex.tools import Registry, Tool
from cortex.tools.gmail import OAuthError, Token
from cortex.tools.jira import JiraClient
from cortex.tools.notion import NotionClient
from cortex.tools.write import Writer

logger = logging.getLogger(__name__)

# The readiness check is a live call with a person waiting on it.
READINESS_TIMEOUT = 15.0
READINESS_MAX_RETRIES = 1
READINESS_RETRY_DELAY = 1.0
# Negative disables pacing between requests.
READINESS_MIN_INTERVAL = -1.0

UNDECRYPTABLE = "stored credentials could not be decrypted — reconnect the source"


class NoSourcesConnected(Exception):
    """The account has nothing to search: no connections, and either no demo workspace or the
    demo not asked for.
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
            tools.extend(built.tools())
            connected.append(info.source)

        # The listing is ordered by source, so this already is.
        sources = Sources(mode=MODE_USER, connected=tuple(connected))
        registry = Registry(*tools)
        if not connected:
            raise NoUsableSources(
                f"connections: every connection for user {user_id} is errored", registry, sources
            )
        return registry, sources

    def writers_for_user(self, user_id: UUID) -> ActionRegistry:
        """The executors for one user's approved writes."""
        infos = self._service.list(user_id)
        if mode(len(infos), self._service.use_demo(user_id)) == MODE_DEMO:
            # A demo-workspace user has no connections of their own to execute
            # against, and the demo credentials are not theirs to write with.
            return ActionRegistry()

        writers: list[Writer] = []
        for info in infos:
            if info.status == STATUS_ERROR or not info.writes_enabled:
                continue
            built = self._build_source(user_id, info)
            if built is None:
                continue
            writers.extend(built.writers())
        return ActionRegistry(*writers)

    def check_write_readiness(self, user_id: UUID, source: str) -> None:
        """Whether writes can be enabled for one source, so a user is never told writes are on
        for a credential that cannot perform them.
        """
        if not any(info.source == source for info in self._service.list(user_id)):
            raise NoConnectionError("connections: no connection on file")

        if source == SOURCE_JIRA:
            jira = self._service.load(user_id, SOURCE_JIRA, JiraCredentials)
            try:
                # Paced like the paste flow rather than like a run: a person is
                # watching a toggle, so it gets one more attempt and then an answer.
                client, _ = jira_client(
                    user_id,
                    jira,
                    http_client=httpx.Client(timeout=READINESS_TIMEOUT),
                    max_retries=READINESS_MAX_RETRIES,
                    min_interval=READINESS_MIN_INTERVAL,
                    max_retry_delay=READINESS_RETRY_DELAY,
                )
            except ValueError as exc:
                raise WritesUnavailable(str(exc)) from exc
            # A transport failure propagates: unreachable right now is not the
            # same as unauthorized, and the handler answers "try again".
            missing = client.missing_write_permissions()
            if missing:
                raise WritesUnavailable(
                    "this Jira account is missing the permissions Crossread would need "
                    f"({', '.join(missing)}). Ask a site admin to grant them, then try again"
                )
            return

        if source == SOURCE_GMAIL:
            gmail = self._service.load(user_id, SOURCE_GMAIL, GmailCredentials)
            if not gmail_can_send(gmail):
                raise WritesUnavailable(
                    "sending mail needs permission this connection was not given. Reconnect Gmail "
                    "to grant it — Google will ask you specifically about sending mail on your "
                    "behalf"
                )
            return

        if source == SOURCE_NOTION:
            # Nothing to check: Notion reports no capabilities, and a trial write
            # is the unattended side effect the approval gate exists to prevent.
            return

        raise WritesUnavailable(f"unknown source {source!r}")

    def _build_source(self, user_id: UUID, info: Info) -> SourceClients | None:
        """One connection's tools, or None when it is permanently broken."""
        try:
            if info.source == SOURCE_JIRA:
                return self._jira(user_id, info)
            if info.source == SOURCE_NOTION:
                return self._notion(user_id, info)
            if info.source == SOURCE_GMAIL:
                return self._gmail(user_id, info)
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

    def _jira(self, user_id: UUID, info: Info) -> SourceClients:
        credentials = self._load(user_id, SOURCE_JIRA, JiraCredentials)
        try:
            client, tokens = jira_client(user_id, credentials)
        except ValueError as exc:
            raise _Broken(str(exc)) from exc
        if tokens is not None:
            # Eager refresh: find a revoked grant while the connection can be marked.
            try:
                tokens.access_token()
            except AuthOAuthError as exc:
                if not exc.permanent():
                    raise
                raise _Broken(
                    f"Jira access was revoked or expired — reconnect Jira ({exc})"
                ) from exc
        return SourceClients(source=SOURCE_JIRA, client=client, writes_enabled=info.writes_enabled)

    def _notion(self, user_id: UUID, info: Info) -> SourceClients:
        credentials = self._load(user_id, SOURCE_NOTION, NotionCredentials)
        try:
            client = NotionClient(token=credentials.token)
        except ValueError as exc:
            raise _Broken(str(exc)) from exc
        return SourceClients(
            source=SOURCE_NOTION, client=client, writes_enabled=info.writes_enabled
        )

    def _gmail(self, user_id: UUID, info: Info) -> SourceClients:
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
        # Reduced here rather than trusted from the column: a token that never
        # got the send scope cannot send, whatever the flag says.
        return SourceClients(
            source=SOURCE_GMAIL,
            client=build_client(source),
            gmail_sender=info.identity.get("email", ""),
            gmail_can_draft=gmail_can_draft(credentials),
            writes_enabled=info.writes_enabled and gmail_can_send(credentials),
            allowed_domains=tuple(settings.GMAIL_SEND_ALLOWED_DOMAINS),
        )

    def _load[C: (JiraCredentials, NotionCredentials, GmailCredentials)](
        self, user_id: UUID, source: str, cls: type[C]
    ) -> C:
        try:
            return self._service.load(user_id, source, cls)
        except NoConnectionError as exc:
            raise _Vanished from exc
        except UnusableCredentials as exc:
            raise _Broken(UNDECRYPTABLE) from exc


def jira_client(
    user_id: UUID, credentials: JiraCredentials, **transport: Any
) -> tuple[JiraClient, AtlassianTokens | None]:
    """Basic auth for a pasted API token, Atlassian's gateway plus a refreshing bearer for OAuth."""
    if not credentials.oauth:
        # Re-vetted here, not only at paste time, so a stored URL cannot point
        # a run at an internal host.
        base_url = validate_jira_base_url(credentials.base_url)
        client = JiraClient(
            base_url=base_url,
            email=credentials.email,
            api_token=credentials.api_token,
            **transport,
        )
        return client, None
    if not atlassian_configured():
        raise ValueError(
            "this server no longer has its Atlassian app configured — connect Jira with an "
            "API token instead"
        )
    if not credentials.cloud_id:
        raise ValueError("stored Jira connection has no site — reconnect Jira")
    tokens = AtlassianTokens(user_id, credentials.refresh_token)
    # A fixed gateway, nothing to vet; the site URL only feeds browse links.
    client = JiraClient(
        base_url=jira_api_base(credentials.cloud_id),
        site_url=credentials.base_url,
        access_token=tokens.access_token,
        **transport,
    )
    return client, tokens


class _Broken(Exception):
    """This credential will not work again without the user reconnecting, and
    the message is safe to store on the row and show on the card."""


class _Vanished(Exception):
    """The connection was deleted between the listing and the load."""


_builder: RegistryBuilder | None = None


def build_registry_builder() -> RegistryBuilder:
    """The process-wide builder, built once."""
    global _builder
    if _builder is None:
        from cortex.tools.registry import build_demo_registry

        service = build_connection_service()
        _builder = RegistryBuilder(
            service, build_demo_registry() if service.demo_available() else None
        )
    return _builder
