"""The OAuth 2.0 authorization-code primitives Cortex hand-rolls.

Ports `internal/auth/oauth.go`. Hand-rolled rather than configured through
`django-allauth`, because the state parameter, the PKCE verifier and the nonce
each defend a different attack and being able to say which is which is the point
of having written it.
"""

from __future__ import annotations

import base64
import hashlib
import json
import secrets
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from urllib.parse import urlencode

import httpx

# Bounds one trip to a consent screen and back.
STATE_TTL = timedelta(minutes=10)

# One exchange. Google answers in well under a second; this only stops a hung
# connection holding a request open.
EXCHANGE_TIMEOUT = 15.0

FORM_CONTENT_TYPE = "application/x-www-form-urlencoded"


class OAuthError(Exception):
    """A failure from an OAuth token endpoint.

    Carries Google's own `error`/`error_description`, never the code, the
    verifier or the token — this string is logged and, for Gmail, stored on the
    connection row as the reason to reconnect.
    """

    def __init__(self, status_code: int, code: str = "", description: str = "") -> None:
        self.status_code = status_code
        self.code = code
        self.description = description
        if code and description:
            rendered = f"oauth {code}: {description}"
        elif code:
            rendered = f"oauth {code} (HTTP {status_code})"
        else:
            rendered = f"oauth failed with HTTP {status_code}"
        super().__init__(rendered)

    def permanent(self) -> bool:
        """An `invalid_grant` means the grant is gone and no retry brings it
        back; only re-consent will."""
        return 400 <= self.status_code < 500 and self.status_code != 429


class NoRefreshTokenError(OAuthError):
    """The provider omitted the refresh token a flow required."""

    def __init__(self) -> None:
        super().__init__(200, "no_refresh_token", "token response carried no refresh token")


def random_state() -> str:
    """32 bytes of URL-safe randomness, for a state or a nonce."""
    return secrets.token_urlsafe(32)


@dataclass(frozen=True)
class PKCE:
    """One authorization attempt's proof key."""

    verifier: str
    challenge: str = ""


def new_pkce() -> PKCE:
    """Generate an S256 verifier and its challenge."""
    verifier = secrets.token_urlsafe(64)
    return PKCE(verifier=verifier, challenge=challenge_for(verifier))


def challenge_for(verifier: str) -> str:
    digest = hashlib.sha256(verifier.encode()).digest()
    return base64.urlsafe_b64encode(digest).decode().rstrip("=")


@dataclass(frozen=True)
class Token:
    """The result of a code exchange."""

    access_token: str = ""
    refresh_token: str = ""
    token_type: str = ""
    # The space-separated list the provider actually granted, which is not
    # necessarily what was asked for: a consent screen has tick boxes.
    scope: str = ""
    # The OIDC identity assertion. Present only when `openid` was requested.
    id_token: str = ""
    expiry: datetime | None = None


@dataclass(frozen=True)
class OAuthClient:
    """A client registration: the id/secret pair and the provider's endpoints."""

    client_id: str
    client_secret: str
    auth_url: str
    token_url: str

    def auth_code_url(
        self,
        *,
        redirect_uri: str,
        state: str,
        scopes: list[str],
        pkce: PKCE | None = None,
        extra: dict[str, str] | None = None,
    ) -> str:
        """Build the consent URL the browser is sent to."""
        query: dict[str, str] = {
            "client_id": self.client_id,
            "redirect_uri": redirect_uri,
            "response_type": "code",
            "scope": " ".join(scopes),
            "state": state,
        }
        if pkce is not None:
            query["code_challenge"] = pkce.challenge
            query["code_challenge_method"] = "S256"
        query.update(extra or {})
        return f"{self.auth_url}?{urlencode(query)}"

    def exchange_code(
        self,
        *,
        code: str,
        redirect_uri: str,
        pkce: PKCE | None = None,
        require_refresh_token: bool = False,
        http_client: httpx.Client | None = None,
    ) -> Token:
        """Swap an authorization code for a token.

        `require_refresh_token` is the Gmail connect flow's: a refresh token is
        the whole point of that grant, while a plain sign-in never receives one
        and must not demand it.
        """
        form = {
            "client_id": self.client_id,
            "client_secret": self.client_secret,
            "code": code,
            "redirect_uri": redirect_uri,
            "grant_type": "authorization_code",
        }
        if pkce is not None:
            form["code_verifier"] = pkce.verifier

        client = http_client or httpx.Client(timeout=EXCHANGE_TIMEOUT)
        try:
            response = client.post(
                self.token_url,
                content=urlencode(form).encode(),
                headers={"Content-Type": FORM_CONTENT_TYPE},
            )
        finally:
            if http_client is None:
                client.close()

        if response.status_code // 100 != 2:
            raise parse_oauth_error(response.status_code, response.content)

        body = _decode(response.content)
        access_token = body.get("access_token")
        if not isinstance(access_token, str) or not access_token:
            raise OAuthError(response.status_code, "invalid_response", "no access token returned")
        refresh_token = _text(body.get("refresh_token"))
        if require_refresh_token and not refresh_token:
            raise NoRefreshTokenError()

        expires_in = body.get("expires_in")
        seconds = float(expires_in) if isinstance(expires_in, int | float) else 0.0
        return Token(
            access_token=access_token,
            refresh_token=refresh_token,
            token_type=_text(body.get("token_type")),
            scope=_text(body.get("scope")),
            id_token=_text(body.get("id_token")),
            expiry=datetime.now(UTC) + timedelta(seconds=seconds),
        )


def parse_oauth_error(status: int, raw: bytes) -> OAuthError:
    """Extract the standard `{error, error_description}` shape."""
    body = _decode(raw)
    return OAuthError(status, _text(body.get("error")), _text(body.get("error_description")))


def _decode(raw: bytes) -> dict[str, object]:
    try:
        body = json.loads(raw or b"{}")
    except ValueError:
        return {}
    return body if isinstance(body, dict) else {}


def _text(value: object) -> str:
    return value if isinstance(value, str) else ""


@dataclass(frozen=True)
class StateCookie:
    """The three values a consent round trip parks in one short-lived cookie.

    All three travel together because all three are needed on the callback and
    none is a secret once the flow completes.
    """

    state: str
    verifier: str
    # The nonce for sign-in; the connect flow carries its intent here instead.
    third: str = ""

    def encode(self) -> str:
        return f"{self.state}.{self.verifier}.{self.third}"
