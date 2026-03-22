"""The one path to `user_connections`.

Ports `internal/connections/service.go`, mirroring `KeyService`: everything above
this handles either ciphertext or short-lived plaintext, and nothing else in the
codebase touches the cipher. `identity` is the one thing a connection will show
back, and it holds display facts only — a site URL, an account name, a mailbox
address. Nothing secret ever goes in it.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from typing import Any
from urllib.parse import urlsplit
from uuid import UUID

from cortex.agent.prompt import MODE_DEMO, MODE_USER
from cortex.keys.cipher import Cipher, UnusableCredentials, build_cipher
from cortex.models import User, UserConnection

SOURCE_JIRA = "jira"
SOURCE_NOTION = "notion"
SOURCE_GMAIL = "gmail"

# Sorted, because this is also the order every listing and every queued crawl
# reports in.
SOURCES = (SOURCE_GMAIL, SOURCE_JIRA, SOURCE_NOTION)

STATUS_ACTIVE = "active"
STATUS_ERROR = "error"

# The mode of an account that has connected nothing and has not asked for the
# demo workspace. It is a state of an ACCOUNT, not of a run — a run in this
# state never starts, so `Sources` never carries it and the trace contract is
# unchanged.
MODE_NONE = "none"

BASE_URL_SHAPE = "base_url must be your Jira site URL, e.g. https://your-site.atlassian.net"
BASE_URL_HTTPS = "base_url must use https — Jira Cloud sites are always https"
BASE_URL_PLAIN = "base_url must be a plain site URL without credentials, query, or fragment"


class NoConnectionError(Exception):
    """The user has no stored connection for this source."""


def valid_source(name: str) -> bool:
    return name in SOURCES


@dataclass(frozen=True)
class JiraCredentials:
    """Every field defaults to empty so a truncated blob degrades into a
    connection that fails validation, rather than one that fails to load."""

    base_url: str = ""
    email: str = ""
    api_token: str = ""


@dataclass(frozen=True)
class NotionCredentials:
    token: str = ""


@dataclass(frozen=True)
class GmailCredentials:
    refresh_token: str = ""
    # The space-separated scope list Google actually GRANTED, which is the only
    # way to answer "can this token send mail?" without trying to send mail.
    # Absent on connections made before writes existed, which correctly reads as
    # "no send scope" and requires re-consent.
    scopes: str = ""


@dataclass(frozen=True)
class Info:
    """What the API may show about a connection: identity and status, never
    credentials."""

    source: str
    status: str
    last_error: str
    identity: dict[str, str]
    updated_at: datetime
    writes_enabled: bool


class ConnectionService:
    """Reads and writes users' encrypted source connections."""

    def __init__(self, cipher: Cipher, demo_sources: list[str] | None = None) -> None:
        self._cipher = cipher
        # Held here because "can this user run anything?" and "should the demo
        # card be offered?" are both questions about a user AND the deployment,
        # and answering them in one place keeps the API and the registry builder
        # from drifting apart on what demo mode means.
        self._demo_sources = sorted(demo_sources or [])

    # ------------------------------------------------------------ deployment --

    def demo_available(self) -> bool:
        """Whether this deployment has a demo workspace to offer at all."""
        return bool(self._demo_sources)

    def demo_sources(self) -> list[str]:
        return list(self._demo_sources)

    # ----------------------------------------------------------- credentials --

    def save(
        self,
        user_id: UUID,
        source: str,
        credentials: JiraCredentials | NotionCredentials | GmailCredentials,
        identity: dict[str, str],
    ) -> None:
        """Encrypt and store one source's credentials.

        Reconnecting replaces the credential and clears `status`/`last_error` in
        the same write, and leaves `writes_enabled` alone — revoking a
        permission has to be something somebody asks for.
        """
        if not valid_source(source):
            raise ValueError(f"connections: unknown source {source!r}")
        ciphertext = self._cipher.encrypt(json.dumps(asdict(credentials)))
        UserConnection.objects.update_or_create(
            user_id=user_id,
            source=source,
            defaults={
                "credentials_ciphertext": ciphertext,
                "identity": identity,
                "status": STATUS_ACTIVE,
                "last_error": None,
            },
        )

    def load[C: (JiraCredentials, NotionCredentials, GmailCredentials)](
        self, user_id: UUID, source: str, cls: type[C]
    ) -> C:
        """Decrypt one connection. The plaintext exists only in the caller's
        memory for one request or run: decrypt → construct client → discard."""
        row = UserConnection.objects.filter(user_id=user_id, source=source).first()
        if row is None:
            raise NoConnectionError("connections: no connection on file")
        plaintext = self._cipher.decrypt(bytes(row.credentials_ciphertext))
        try:
            decoded = json.loads(plaintext)
        except ValueError as exc:
            raise UnusableCredentials("connections: stored credentials are unusable") from exc
        if not isinstance(decoded, dict):
            raise UnusableCredentials("connections: stored credentials are unusable")
        known = {field.name for field in fields(cls)}
        return cls(**{key: value for key, value in decoded.items() if key in known})

    # ---------------------------------------------------------------- status --

    def list(self, user_id: UUID) -> list[Info]:
        """Every connection a user has, ordered by source. Credentials stay
        ciphertext and never leave this module."""
        rows = UserConnection.objects.filter(user_id=user_id).order_by("source")
        return [
            Info(
                source=row.source,
                status=row.status,
                last_error=row.last_error or "",
                identity=_identity(row.identity),
                updated_at=row.updated_at,
                writes_enabled=row.writes_enabled,
            )
            for row in rows
        ]

    def delete(self, user_id: UUID, source: str) -> None:
        deleted, _ = UserConnection.objects.filter(user_id=user_id, source=source).delete()
        if not deleted:
            raise NoConnectionError("connections: no connection on file")

    def mark_error(self, user_id: UUID, source: str, msg: str) -> None:
        """Record that a stored credential stopped working.

        The row is KEPT, so the UI can say "reconnect" and the user's runs stay
        in user mode — an errored source is dropped from a run's registry, never
        silently replaced by demo data. `msg` must be a safe provider message.
        """
        UserConnection.objects.filter(user_id=user_id, source=source).update(
            status=STATUS_ERROR, last_error=msg
        )

    def set_writes_enabled(self, user_id: UUID, source: str, enabled: bool) -> None:
        """A pure database flip with no network call, which is what makes
        disabling writes — needing no permission at all — independent of any
        upstream system being reachable."""
        updated = UserConnection.objects.filter(user_id=user_id, source=source).update(
            writes_enabled=enabled
        )
        if not updated:
            raise NoConnectionError("connections: no connection on file")

    # ------------------------------------------------------------------ mode --

    def use_demo(self, user_id: UUID) -> bool:
        return bool(
            User.objects.filter(id=user_id).values_list("use_demo_workspace", flat=True).first()
        )

    def set_use_demo(self, user_id: UUID, value: bool) -> None:
        User.objects.filter(id=user_id).update(use_demo_workspace=value)

    def has_sources(self, user_id: UUID) -> bool:
        """Whether this user's runs would have anything at all to search.

        The chat handler calls it before creating anything, so a user with
        nothing connected gets a conflict that routes them to Connections rather
        than a run row that exists only to fail.
        """
        count = UserConnection.objects.filter(user_id=user_id).count()
        resolved = mode(count, self.use_demo(user_id))
        if resolved == MODE_NONE:
            return False
        if resolved == MODE_DEMO:
            # The toggle is on, but a deployment without a demo workspace has
            # nothing behind it.
            return self.demo_available()
        return True


def mode(connection_count: int, use_demo: bool) -> str:
    """Which workspace a user's runs see.

    Zero connections used to mean demo, and that was wrong: it made someone
    else's data the default identity of every new account, so signing in was
    enough to search the operator's real mailbox and Jira. The demo workspace is
    now somewhere a user chooses to go.

    User mode is all-or-nothing: an errored connection still counts as a
    connection, so a broken credential never silently swaps real sources for
    demo data.
    """
    if use_demo:
        # The toggle wins over connections: a user with sources connected can
        # still ask to see the demo workspace.
        return MODE_DEMO
    if connection_count > 0:
        return MODE_USER
    return MODE_NONE


def gmail_can_send(credentials: GmailCredentials) -> bool:
    """Whether a stored Gmail credential carries the send scope.

    The entries are scanned rather than the whole string tested, because Google
    returns granted scopes in an unpredictable order and may include others.
    """
    from cortex.tools.gmail.oauth import SCOPE_SEND

    return SCOPE_SEND in credentials.scopes.split()


def validate_jira_base_url(raw: str) -> str:
    """Normalise and vet a user-supplied Jira site URL.

    The server fetches this URL — at paste time and on every run — so it is an
    SSRF surface. HTTPS is required (every Jira Cloud site is HTTPS, and plain
    HTTP would both hand the pasted token to a cleartext host and invite probing
    internal services); loopback is exempt for local development. Userinfo, a
    query and a fragment have no place in a site URL and are refused rather than
    silently dropped.
    """
    trimmed = raw.strip().rstrip("/")
    parsed = urlsplit(trimmed)
    if not parsed.netloc or not parsed.hostname:
        raise ValueError(BASE_URL_SHAPE)

    hostname = parsed.hostname
    loopback = hostname in {"localhost", "::1"} or hostname.startswith("127.")
    if parsed.scheme == "http":
        if not loopback:
            raise ValueError(BASE_URL_HTTPS)
    elif parsed.scheme != "https":
        raise ValueError(BASE_URL_SHAPE)

    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError(BASE_URL_PLAIN)
    return trimmed


def _identity(raw: Any) -> dict[str, str]:
    """Display facts only, and tolerant of a malformed blob: an identity is copy
    on a card, and a bad one must not fail a listing."""
    if not isinstance(raw, dict):
        return {}
    return {str(key): str(value) for key, value in raw.items() if isinstance(value, str)}


def build_connection_service() -> ConnectionService:
    from cortex.rag.factory import demo_source_names

    return ConnectionService(build_cipher(), demo_source_names())
