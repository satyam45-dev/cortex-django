"""Google sign-in: the consent URL, the code exchange, and ID-token verification.

Ports `internal/auth/oidc.go`. The verification is hand-rolled on `cryptography`
primitives rather than a JWT library, and the reason is the one line that says
`alg != "RS256"` — a library mostly adds the algorithm-confusion surface this
avoids by accepting exactly one algorithm.
"""

from __future__ import annotations

import base64
import json
import time
from dataclasses import dataclass
from typing import Any

import httpx
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import padding

from cortex.auth.jwks import JWKSCache
from cortex.auth.oauth import PKCE, OAuthClient, Token

GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
GOOGLE_JWKS_URL = "https://www.googleapis.com/oauth2/v3/certs"
GOOGLE_ISSUER = "https://accounts.google.com"

# Identity only, never data access: source scopes belong to their own flows and
# their own tokens.
LOGIN_SCOPES = ["openid", "email", "profile"]

# Tolerance on the `exp` check. Google's clock and this machine's disagree by
# seconds at most; a minute absorbs that without extending a token's life.
CLOCK_SKEW = 60.0


class IDTokenError(Exception):
    """An ID token that failed verification, for any reason.

    One error type on purpose: every branch answers the caller with the same
    401, and telling a forger which check they failed is free help.
    """


@dataclass(frozen=True)
class IDClaims:
    """The verified identity from an ID token."""

    sub: str
    email: str
    name: str = ""
    picture: str = ""
    # Echoes the value the login URL sent; the callback compares it to the one
    # parked in the state cookie, binding this token to this login attempt.
    nonce: str = ""


@dataclass(frozen=True)
class OIDC:
    """Drives the Google sign-in flow."""

    client: OAuthClient
    jwks: JWKSCache
    redirect_uri: str
    issuer: str = GOOGLE_ISSUER

    def login_url(self, state: str, pkce: PKCE, nonce: str) -> str:
        return self.client.auth_code_url(
            redirect_uri=self.redirect_uri,
            state=state,
            scopes=LOGIN_SCOPES,
            pkce=pkce,
            extra={"nonce": nonce},
        )

    def exchange(self, code: str, pkce: PKCE, *, http_client: httpx.Client | None = None) -> Token:
        """Sign-in needs no refresh token: the session outlives the tokens and
        Google is consulted again only at the next login."""
        return self.client.exchange_code(
            code=code, redirect_uri=self.redirect_uri, pkce=pkce, http_client=http_client
        )

    def verify_id_token(self, raw: str) -> IDClaims:
        """Check the RS256 signature against the JWKS, then iss/aud/exp."""
        parts = raw.split(".")
        if len(parts) != 3:
            raise IDTokenError("auth: ID token is not a JWT")

        header = _segment(parts[0], "header")
        # Exactly RS256. Accepting whatever the header claims is the classic JWT
        # vulnerability ("alg":"none", or HS256 keyed with the public key).
        if header.get("alg") != "RS256":
            raise IDTokenError(f"auth: ID token alg {header.get('alg')!r} is not RS256")
        kid = header.get("kid")
        if not isinstance(kid, str) or not kid:
            raise IDTokenError("auth: ID token header carries no kid")

        key = self.jwks.key(kid)
        try:
            signature = _b64url(parts[2])
        except ValueError as exc:
            raise IDTokenError("auth: ID token signature is not base64url") from exc
        try:
            key.verify(
                signature,
                f"{parts[0]}.{parts[1]}".encode(),
                padding.PKCS1v15(),
                hashes.SHA256(),
            )
        except InvalidSignature as exc:
            raise IDTokenError("auth: ID token signature invalid") from exc

        payload = _segment(parts[1], "payload")
        issuer = self.issuer or GOOGLE_ISSUER
        # Google historically issued both forms; both attest the same issuer.
        if payload.get("iss") not in {issuer, issuer.removeprefix("https://")}:
            raise IDTokenError(f"auth: ID token issuer {payload.get('iss')!r} is not {issuer!r}")
        if payload.get("aud") != self.client.client_id:
            raise IDTokenError("auth: ID token audience is not this client")
        exp = payload.get("exp")
        if not isinstance(exp, int | float) or time.time() - CLOCK_SKEW > exp:
            raise IDTokenError("auth: ID token expired")

        sub, email = _text(payload.get("sub")), _text(payload.get("email"))
        if not sub or not email:
            raise IDTokenError("auth: ID token carries no identity")
        # Accounts are keyed and linked by email, so an unverified email claim is
        # an account-takeover primitive: Google will assert addresses it has not
        # verified, and accepting one would let that assertion capture an
        # existing user's row — their conversations, and the key funding them.
        if payload.get("email_verified") is not True:
            raise IDTokenError("auth: ID token email is not verified")

        return IDClaims(
            sub=sub,
            email=email,
            name=_text(payload.get("name")),
            picture=_text(payload.get("picture")),
            nonce=_text(payload.get("nonce")),
        )


def _segment(part: str, what: str) -> dict[str, Any]:
    try:
        decoded = json.loads(_b64url(part))
    except ValueError as exc:
        raise IDTokenError(f"auth: decode ID token {what}") from exc
    if not isinstance(decoded, dict):
        raise IDTokenError(f"auth: ID token {what} is not an object")
    return decoded


def _b64url(part: str) -> bytes:
    return base64.urlsafe_b64decode(part + "=" * (-len(part) % 4))


def _text(value: object) -> str:
    return value if isinstance(value, str) else ""
