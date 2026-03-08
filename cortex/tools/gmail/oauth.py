"""OAuth against Google: the credential file, the on-disk token cache, and the
refreshing `TokenSource` the Gmail client authorizes every request with.

The cached token holds a *refresh* token, which does not expire. It is a
long-lived credential to a real mailbox, so it is written 0600, never logged,
and never printed.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Protocol, runtime_checkable
from urllib.parse import urlencode, urlparse

import httpx

from cortex.tools.transport import Client, permanent_status

logger = logging.getLogger(__name__)

# Read mail — all the agent path ever needs.
SCOPE_READONLY = "https://www.googleapis.com/auth/gmail.readonly"
# Place fixture messages; requested by the auth CLI because the token is shared.
SCOPE_INSERT = "https://www.googleapis.com/auth/gmail.insert"
# Requested ONLY when a user explicitly enables writes, never bundled into the
# read connection, so a user who never enabled writes holds no token that sends.
SCOPE_SEND = "https://www.googleapis.com/auth/gmail.send"
# Creating the fixture label fails with a 403 without this.
SCOPE_LABELS = "https://www.googleapis.com/auth/gmail.labels"

DEFAULT_TOKEN_PATH = ".gmail-token.json"
DEFAULT_AUTH_URI = "https://accounts.google.com/o/oauth2/auth"
DEFAULT_TOKEN_URI = "https://oauth2.googleapis.com/token"

TOKEN_FILE_MODE = 0o600
# How long before expiry a token counts as expired: covers clock skew and the
# round trip, so a token cannot expire between the check and the request.
REFRESH_SKEW = 60.0

FORM_CONTENT_TYPE = "application/x-www-form-urlencoded"


@runtime_checkable
class TokenProvider(Protocol):
    """What `GmailClient` needs from a token source, and all a fake has to be."""

    def access_token(self) -> str: ...


class OAuthError(Exception):
    """A failure from Google's token endpoint."""

    def __init__(self, status_code: int, code: str = "", description: str = "") -> None:
        self.status_code = status_code
        self.code = code
        self.description = description
        rendered = f"gmail-oauth: HTTP {status_code}"
        if code:
            rendered += f" ({code})"
        if description:
            rendered += f": {description}"
        super().__init__(rendered)

    def permanent(self) -> bool:
        return permanent_status(self.status_code)


def parse_oauth_error(status: int, raw: bytes) -> Exception:
    try:
        body = json.loads(raw or b"{}")
    except ValueError:
        return OAuthError(status)
    if not isinstance(body, dict):
        return OAuthError(status)
    code = body.get("error")
    description = body.get("error_description")
    return OAuthError(
        status,
        code if isinstance(code, str) else "",
        description if isinstance(description, str) else "",
    )


@dataclass(frozen=True)
class Credentials:
    """The OAuth client from the downloaded Google credential file."""

    client_id: str
    client_secret: str
    auth_uri: str = DEFAULT_AUTH_URI
    token_uri: str = DEFAULT_TOKEN_URI


def load_credentials(path: str | Path) -> Credentials:
    """Read an OAuth client credential file. A Desktop client nests everything
    under "installed", a Web client under "web"."""
    location = Path(path)
    try:
        raw = location.read_text()
    except OSError as exc:
        raise ValueError(f"gmail: read credentials {location}: {exc}") from exc
    try:
        parsed = json.loads(raw)
    except ValueError as exc:
        raise ValueError(f"gmail: parse credentials {location}: {exc}") from exc

    body: Any = None
    if isinstance(parsed, dict):
        body = parsed.get("installed") or parsed.get("web")
    if not isinstance(body, dict):
        raise ValueError(
            f'gmail: {location} has neither an "installed" nor a "web" client; '
            "download the OAuth *Desktop* client JSON from Google Cloud"
        )
    client_id = body.get("client_id")
    client_secret = body.get("client_secret")
    if not isinstance(client_id, str) or not isinstance(client_secret, str):
        raise ValueError(f"gmail: {location} is missing client_id or client_secret")
    auth_uri = body.get("auth_uri")
    token_uri = body.get("token_uri")
    return Credentials(
        client_id=client_id,
        client_secret=client_secret,
        auth_uri=auth_uri if isinstance(auth_uri, str) and auth_uri else DEFAULT_AUTH_URI,
        token_uri=token_uri if isinstance(token_uri, str) and token_uri else DEFAULT_TOKEN_URI,
    )


@dataclass
class Token:
    """The cached OAuth token. `refresh_token` is the durable part; the rest is
    a cache of the most recent exchange."""

    refresh_token: str
    access_token: str = ""
    token_type: str = ""
    expiry: datetime | None = None
    scope: str = ""

    def valid(self) -> bool:
        if not self.access_token or self.expiry is None:
            return False
        return datetime.now(UTC) + timedelta(seconds=REFRESH_SKEW) < self.expiry

    def to_json(self) -> dict[str, Any]:
        data: dict[str, Any] = {"refresh_token": self.refresh_token}
        if self.access_token:
            data["access_token"] = self.access_token
        if self.token_type:
            data["token_type"] = self.token_type
        if self.expiry is not None:
            data["expiry"] = self.expiry.isoformat()
        if self.scope:
            data["scope"] = self.scope
        return data


def parse_token(raw: str, source: str) -> Token:
    """Decode token JSON. `source` names the file or the environment variable,
    so a failure points at where the bad token actually came from."""
    try:
        parsed = json.loads(raw)
    except ValueError as exc:
        raise ValueError(f"gmail: parse token {source}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"gmail: parse token {source}: not a JSON object")
    refresh_token = parsed.get("refresh_token")
    if not isinstance(refresh_token, str) or not refresh_token:
        raise ValueError(
            f"gmail: {source} holds no refresh token — authorize again and use the token it writes"
        )
    expiry_raw = parsed.get("expiry")
    expiry: datetime | None = None
    if isinstance(expiry_raw, str) and expiry_raw:
        try:
            expiry = datetime.fromisoformat(expiry_raw)
        except ValueError:
            expiry = None
    return Token(
        refresh_token=refresh_token,
        access_token=str(parsed.get("access_token") or ""),
        token_type=str(parsed.get("token_type") or ""),
        expiry=expiry,
        scope=str(parsed.get("scope") or ""),
    )


def load_token(path: str | Path, fallback_json: str = "") -> Token:
    """Read the cached token, falling back to the raw JSON a host without a
    persistent filesystem supplies in the environment instead."""
    location = Path(path)
    try:
        return parse_token(location.read_text(), str(location))
    except FileNotFoundError:
        if fallback_json:
            return parse_token(fallback_json, "GMAIL_TOKEN_JSON")
        raise ValueError(
            f"gmail: no cached token at {location} and no token JSON in the environment — "
            "authorize once, or supply the token JSON on a host without a persistent filesystem"
        ) from None
    except OSError as exc:
        raise ValueError(f"gmail: read token {location}: {exc}") from exc


def save_token(path: str | Path, token: Token) -> None:
    """Write the token 0600, through a fresh temporary file and a rename.

    Creating with O_EXCL means the mode is never briefly wrong on an existing
    file, and the rename means a crash mid-write cannot destroy the only copy.
    """
    location = Path(path)
    encoded = json.dumps(token.to_json(), indent=2) + "\n"
    directory = location.parent
    directory.mkdir(parents=True, exist_ok=True)

    handle, temp_name = tempfile.mkstemp(prefix=".gmail-token-", suffix=".tmp", dir=directory)
    try:
        os.fchmod(handle, TOKEN_FILE_MODE)
        with os.fdopen(handle, "w") as stream:
            stream.write(encoded)
        os.replace(temp_name, location)
    except OSError:
        Path(temp_name).unlink(missing_ok=True)
        raise


def split_endpoint(endpoint: str) -> tuple[str, str]:
    """Split a token URL into the origin and path shape the transport wants."""
    parsed = urlparse(endpoint.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"gmail: token endpoint must be an http(s) URL, got {endpoint!r}")
    return f"{parsed.scheme}://{parsed.netloc}", parsed.path or "/"


class TokenSource:
    """Hands out access tokens, refreshing and re-persisting as needed.

    Lock-guarded: the agent may run several Gmail tool calls at once, and
    without it each would independently notice the expiry and fire its own
    refresh.
    """

    def __init__(
        self,
        *,
        credentials: Credentials,
        token: Token,
        token_path: str | Path | None = None,
        http_client: httpx.Client | None = None,
        token_url: str = "",
    ) -> None:
        if not token.refresh_token:
            raise ValueError("gmail: a token with a refresh token is required")
        base, path = split_endpoint(token_url or credentials.token_uri)
        self._credentials = credentials
        self._token = token
        self._token_path = Path(token_path) if token_path else None
        self._endpoint_path = path
        self._lock = threading.Lock()
        self._http = Client(
            name="gmail-oauth",
            base_url=base,
            http_client=http_client,
            # The token endpoint is not the rate-limited resource, and these
            # retries sit inside the outer request's own per-tool deadline.
            min_interval=-1,
            max_retries=2,
            max_retry_delay=2.0,
            parse_error=parse_oauth_error,
        )

    @property
    def token(self) -> Token:
        return self._token

    def access_token(self) -> str:
        with self._lock:
            if not self._token.valid():
                self._refresh_locked()
            return self._token.access_token

    def _refresh_locked(self) -> None:
        form = urlencode(
            {
                "client_id": self._credentials.client_id,
                "client_secret": self._credentials.client_secret,
                "refresh_token": self._token.refresh_token,
                "grant_type": "refresh_token",
            }
        ).encode()
        response = self._http.request(
            "POST", self._endpoint_path, raw_body=form, content_type=FORM_CONTENT_TYPE
        )
        if not isinstance(response, dict):
            raise OAuthError(200, "invalid_response", "the token endpoint returned no JSON object")

        access_token = response.get("access_token")
        if not isinstance(access_token, str) or not access_token:
            raise OAuthError(200, "invalid_response", "the token endpoint returned no access token")
        expires_in = response.get("expires_in")
        seconds = float(expires_in) if isinstance(expires_in, int | float) else 0.0

        self._token.access_token = access_token
        self._token.token_type = str(response.get("token_type") or "")
        self._token.expiry = datetime.now(UTC) + timedelta(seconds=seconds)
        if isinstance(response.get("scope"), str) and response["scope"]:
            self._token.scope = response["scope"]
        # Google does not resend the refresh token on a refresh, so the stored
        # one stays; it only rotates when the user revokes access.
        rotated = response.get("refresh_token")
        if isinstance(rotated, str) and rotated:
            self._token.refresh_token = rotated

        if self._token_path is not None:
            try:
                save_token(self._token_path, self._token)
            except OSError as exc:
                # Persisting is a cache optimization: the refresh succeeded and
                # the token in memory is usable, so an unwritable file is logged
                # rather than turned into an outage.
                logger.warning(
                    "refreshed gmail token could not be persisted",
                    extra={"token_path": str(self._token_path), "error": str(exc)},
                )
