"""The OAuth 2.0 / OIDC primitives Cortex hand-rolls, and how they are wired."""

from __future__ import annotations

from django.conf import settings

from cortex.auth import oidc as _oidc
from cortex.auth.cookies import clear_auth_cookie, cookie_attrs, set_auth_cookie
from cortex.auth.jwks import JWKSCache, JWKSError
from cortex.auth.oauth import (
    EXCHANGE_TIMEOUT,
    PKCE,
    STATE_TTL,
    NoRefreshTokenError,
    OAuthClient,
    OAuthError,
    StateCookie,
    Token,
    challenge_for,
    new_pkce,
    parse_oauth_error,
    random_state,
)
from cortex.auth.oidc import (
    CLOCK_SKEW,
    LOGIN_SCOPES,
    OIDC,
    IDClaims,
    IDTokenError,
)
from cortex.auth.session import SESSION_USER_KEY, login, logout, session_user_id

# The sign-in flow's state cookie, scoped so it can never collide with the Gmail
# connect flow's cookie at /api/connections.
STATE_COOKIE_NAME = "cortex_oauth_state"
STATE_COOKIE_PATH = "/api/auth"

CONNECT_STATE_COOKIE_NAME = "cortex_connect_state"
CONNECT_STATE_COOKIE_PATH = "/api/connections"

LOGIN_CALLBACK_PATH = "/api/auth/google/callback"
CONNECT_CALLBACK_PATH = "/api/connections/gmail/callback"

# One cache per key-set URL, so a test pointing at a fake Google never reads
# keys a previous one cached from the real endpoint (or from another fake).
_jwks_caches: dict[str, JWKSCache] = {}


def api_origin() -> str:
    """This server's public origin, which the registered redirect URIs are built
    from. Configured, not inferred: behind a proxy the request cannot say."""
    return str(settings.API_PUBLIC_URL) or f"http://localhost:{settings.PORT}"


def browser_origin() -> str:
    """Where browsers reach this API, and so where OAuth providers send them
    back: the proxy in front of it when there is one."""
    return str(settings.API_BROWSER_URL) or api_origin()


def login_redirect_uri() -> str:
    return browser_origin() + LOGIN_CALLBACK_PATH


def connect_redirect_uri() -> str:
    return browser_origin() + CONNECT_CALLBACK_PATH


def google_client() -> OAuthClient:
    """The sign-in Web OAuth client. The Gmail connect flow uses it too: those
    refresh tokens are minted against it and refresh through it."""
    return OAuthClient(
        client_id=str(settings.GOOGLE_OAUTH_CLIENT_ID),
        client_secret=str(settings.GOOGLE_OAUTH_CLIENT_SECRET),
        auth_url=_oidc.GOOGLE_AUTH_URL,
        token_url=_oidc.GOOGLE_TOKEN_URL,
    )


def jwks_cache() -> JWKSCache:
    url = _oidc.GOOGLE_JWKS_URL
    cache = _jwks_caches.get(url)
    if cache is None:
        cache = JWKSCache(url)
        _jwks_caches[url] = cache
    return cache


def reset_jwks_caches() -> None:
    """Drop every cached key set. For tests; nothing in production calls it."""
    _jwks_caches.clear()


def build_oidc() -> OIDC:
    return OIDC(
        client=google_client(),
        jwks=jwks_cache(),
        redirect_uri=login_redirect_uri(),
        issuer=_oidc.GOOGLE_ISSUER,
    )


__all__ = [
    "CLOCK_SKEW",
    "CONNECT_CALLBACK_PATH",
    "CONNECT_STATE_COOKIE_NAME",
    "CONNECT_STATE_COOKIE_PATH",
    "EXCHANGE_TIMEOUT",
    "LOGIN_CALLBACK_PATH",
    "LOGIN_SCOPES",
    "OIDC",
    "PKCE",
    "SESSION_USER_KEY",
    "STATE_COOKIE_NAME",
    "STATE_COOKIE_PATH",
    "STATE_TTL",
    "IDClaims",
    "IDTokenError",
    "JWKSCache",
    "JWKSError",
    "NoRefreshTokenError",
    "OAuthClient",
    "OAuthError",
    "StateCookie",
    "Token",
    "api_origin",
    "build_oidc",
    "challenge_for",
    "clear_auth_cookie",
    "connect_redirect_uri",
    "cookie_attrs",
    "google_client",
    "jwks_cache",
    "login",
    "login_redirect_uri",
    "logout",
    "new_pkce",
    "parse_oauth_error",
    "random_state",
    "reset_jwks_caches",
    "session_user_id",
    "set_auth_cookie",
]
