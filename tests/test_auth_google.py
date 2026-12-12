"""The hand-rolled Google sign-in flow."""

from __future__ import annotations

import time
from collections.abc import Iterator
from http.cookies import SimpleCookie
from typing import Any
from urllib.parse import parse_qs, urlparse

import pytest
import respx
from django.conf import settings
from django.test import Client
from django.test.utils import override_settings

from cortex import auth as oauth
from cortex.auth import oidc as oidc_module
from cortex.auth.sessionstore import hash_token
from cortex.models import Session, User
from tests import fakegoogle as google

pytestmark = pytest.mark.django_db

LOGIN = "/api/auth/google/login"
CALLBACK = "/api/auth/google/callback"
FRONTEND = "http://localhost:3000"

settings_for_google = override_settings(
    GOOGLE_OAUTH_CLIENT_ID=google.CLIENT_ID,
    GOOGLE_OAUTH_CLIENT_SECRET=google.CLIENT_SECRET,
    FRONTEND_ORIGIN=FRONTEND,
    AUTH_ALLOWED_EMAILS=[],
    API_PUBLIC_URL="http://localhost:8000",
)


@pytest.fixture(autouse=True)
def _fake_google(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Point every Google endpoint at a reserved TLD and drop cached key sets,
    so no test can reach the real Google or reuse another test's keys."""
    monkeypatch.setattr(oidc_module, "GOOGLE_AUTH_URL", google.AUTH_URL)
    monkeypatch.setattr(oidc_module, "GOOGLE_TOKEN_URL", google.TOKEN_URL)
    monkeypatch.setattr(oidc_module, "GOOGLE_JWKS_URL", google.JWKS_URL)
    monkeypatch.setattr(oidc_module, "GOOGLE_ISSUER", google.ISSUER)
    oauth.reset_jwks_caches()
    with settings_for_google:
        yield
    oauth.reset_jwks_caches()


# ------------------------------------------------------------------ login --


def test_the_login_redirect_parks_state_pkce_and_nonce_in_one_cookie(
    anonymous_client: Client,
) -> None:
    response = anonymous_client.get(LOGIN)

    assert response.status_code == 302
    cookie = response.cookies[oauth.STATE_COOKIE_NAME]
    state, verifier, nonce = cookie.value.split(".")
    assert state and verifier and nonce
    assert cookie["httponly"]
    assert cookie["path"] == oauth.STATE_COOKIE_PATH
    assert cookie["max-age"] == int(oauth.STATE_TTL.total_seconds()) == 600

    query = parse_qs(urlparse(response["Location"]).query)
    assert query["state"] == [state]
    assert query["nonce"] == [nonce]
    assert query["code_challenge"] == [oauth.challenge_for(verifier)]
    assert query["code_challenge_method"] == ["S256"]
    assert query["scope"] == ["openid email profile"]
    assert query["response_type"] == ["code"]
    assert query["client_id"] == [google.CLIENT_ID]
    assert query["redirect_uri"] == ["http://localhost:8000/api/auth/google/callback"]


def test_two_logins_never_reuse_a_state(anonymous_client: Client) -> None:
    first = anonymous_client.get(LOGIN).cookies[oauth.STATE_COOKIE_NAME].value
    second = Client().get(LOGIN).cookies[oauth.STATE_COOKIE_NAME].value

    assert first != second


# --------------------------------------------------------------- callback --


def start_login(client: Client) -> tuple[str, str]:
    """Run the login leg and return the state and nonce the cookie holds."""
    client.get(LOGIN)
    state, _, nonce = client.cookies[oauth.STATE_COOKIE_NAME].value.split(".")
    return state, nonce


def mount(token_body: dict[str, Any], *, jwks: dict[str, Any] | None = None) -> None:
    respx.post(google.TOKEN_URL).respond(json=token_body)
    respx.get(google.JWKS_URL).respond(json=jwks if jwks is not None else google.jwks())


@respx.mock
def test_the_happy_path_creates_the_user_and_a_session(anonymous_client: Client) -> None:
    state, nonce = start_login(anonymous_client)
    mount(google.token_response(google.id_token(nonce=nonce, email="New.Person@Example.com")))

    response = anonymous_client.get(CALLBACK, {"state": state, "code": "the-code"})

    assert response.status_code == 302
    assert response["Location"] == FRONTEND + "/"
    user = User.objects.get(email="new.person@example.com")
    assert user.google_sub == "google-sub-1"
    assert user.name == "A Person"
    assert user.avatar_url == "https://example.test/avatar.png"
    assert anonymous_client.session[oauth.SESSION_USER_KEY] == str(user.id)


@respx.mock
def test_the_exchange_carries_the_code_verifier(anonymous_client: Client) -> None:
    """PKCE guards the code: an intercepted one is useless without the verifier."""
    anonymous_client.get(LOGIN)
    state, verifier, nonce = anonymous_client.cookies[oauth.STATE_COOKIE_NAME].value.split(".")
    route = respx.post(google.TOKEN_URL).respond(
        json=google.token_response(google.id_token(nonce=nonce))
    )
    respx.get(google.JWKS_URL).respond(json=google.jwks())

    anonymous_client.get(CALLBACK, {"state": state, "code": "the-code"})

    form = parse_qs(route.calls.last.request.content.decode())
    assert form["code_verifier"] == [verifier]
    assert form["code"] == ["the-code"]
    assert form["grant_type"] == ["authorization_code"]


@respx.mock
def test_the_state_cookie_is_cleared_on_the_callback(anonymous_client: Client) -> None:
    state, nonce = start_login(anonymous_client)
    mount(google.token_response(google.id_token(nonce=nonce)))

    response = anonymous_client.get(CALLBACK, {"state": state, "code": "the-code"})

    cleared = response.cookies[oauth.STATE_COOKIE_NAME]
    assert cleared.value == ""
    assert cleared["max-age"] == 0
    # Cleared with the attributes it was set with, or it is not cleared at all.
    assert cleared["path"] == oauth.STATE_COOKIE_PATH
    assert cleared["samesite"] == "Lax"


def test_a_missing_state_cookie_is_a_bad_request_with_instructions(
    anonymous_client: Client,
) -> None:
    response = anonymous_client.get(CALLBACK, {"state": "s", "code": "c"})

    assert response.status_code == 400
    assert response.json() == {
        "error": "login state missing or expired — start again at /api/auth/google/login"
    }


def test_a_malformed_state_cookie_is_a_bad_request(anonymous_client: Client) -> None:
    anonymous_client.cookies[oauth.STATE_COOKIE_NAME] = SimpleCookie(
        f"{oauth.STATE_COOKIE_NAME}=only.two"
    )[oauth.STATE_COOKIE_NAME]

    response = anonymous_client.get(CALLBACK, {"state": "only", "code": "c"})

    assert response.status_code == 400
    assert response.json() == {"error": "login state malformed — start again"}


@respx.mock
def test_a_wrong_state_is_rejected(anonymous_client: Client) -> None:
    """State guards the callback request: the browser that comes back must be
    the one that left."""
    start_login(anonymous_client)
    mount(google.token_response(google.id_token(nonce="whatever")))

    response = anonymous_client.get(CALLBACK, {"state": "not-the-state", "code": "c"})

    assert response.status_code == 400
    assert response.json() == {"error": "login state mismatch — start again"}
    assert not User.objects.exclude(email="").exists()


@respx.mock
def test_a_nonce_that_differs_from_the_cookies_is_rejected(anonymous_client: Client) -> None:
    """The nonce guards the ID token: a valid token replayed from another login
    — same client, same user — fails here."""
    state, _ = start_login(anonymous_client)
    mount(google.token_response(google.id_token(nonce="a-nonce-from-another-login")))

    response = anonymous_client.get(CALLBACK, {"state": state, "code": "c"})

    assert response.status_code == 401
    assert response.json() == {"error": "sign-in token rejected"}
    assert not User.objects.exists()


@pytest.mark.parametrize(
    "claims",
    [
        pytest.param({"key": google.FOREIGN_KEY}, id="signed by an unknown key"),
        pytest.param({"aud": "someone-elses-client"}, id="wrong audience"),
        pytest.param({"iss": "https://evil.test"}, id="wrong issuer"),
        pytest.param({"exp": time.time() - 3600}, id="expired"),
        pytest.param({"kid": google.OTHER_KID}, id="unknown kid"),
        pytest.param({"alg": "none"}, id="alg is not RS256"),
        pytest.param({"email_verified": False}, id="unverified email"),
    ],
)
@respx.mock
def test_a_token_failing_any_check_is_rejected(
    anonymous_client: Client, claims: dict[str, Any]
) -> None:
    state, nonce = start_login(anonymous_client)
    mount(google.token_response(google.id_token(nonce=nonce, **claims)))

    response = anonymous_client.get(CALLBACK, {"state": state, "code": "c"})

    assert response.status_code == 401
    assert response.json() == {"error": "sign-in token rejected"}
    assert not User.objects.exists()


@respx.mock
def test_a_failed_code_exchange_is_a_bad_gateway(anonymous_client: Client) -> None:
    state, _ = start_login(anonymous_client)
    respx.post(google.TOKEN_URL).respond(400, json={"error": "invalid_grant"})

    response = anonymous_client.get(CALLBACK, {"state": state, "code": "c"})

    assert response.status_code == 502
    assert response.json() == {"error": "could not complete sign-in with Google"}


def test_a_callback_with_no_code_is_a_bad_request(anonymous_client: Client) -> None:
    state, _ = start_login(anonymous_client)

    response = anonymous_client.get(CALLBACK, {"state": state})

    assert response.status_code == 400
    assert response.json() == {"error": "callback carried no code"}


def test_a_declined_consent_bounces_to_the_login_page(anonymous_client: Client) -> None:
    state, _ = start_login(anonymous_client)

    response = anonymous_client.get(CALLBACK, {"state": state, "error": "access_denied"})

    assert response.status_code == 302
    assert response["Location"] == FRONTEND + "/login?error=access_denied"


@respx.mock
def test_an_email_outside_the_allowlist_is_named_not_silently_bounced(
    anonymous_client: Client,
) -> None:
    state, nonce = start_login(anonymous_client)
    mount(google.token_response(google.id_token(nonce=nonce, email="outsider@example.com")))

    with override_settings(AUTH_ALLOWED_EMAILS=["allowed@example.com"]):
        response = anonymous_client.get(CALLBACK, {"state": state, "code": "c"})

    assert response.status_code == 302
    assert response["Location"] == FRONTEND + "/login?error=not_allowed"
    assert not User.objects.exists()


@respx.mock
def test_the_session_key_changes_across_login(anonymous_client: Client) -> None:
    """Session fixation: an id planted in the browser before sign-in must not be
    valid after it."""
    state, nonce = start_login(anonymous_client)
    planted = "p" * 43  # a well-formed token an attacker set in the victim's browser
    anonymous_client.cookies[settings.SESSION_COOKIE_NAME] = planted
    mount(google.token_response(google.id_token(nonce=nonce)))

    anonymous_client.get(CALLBACK, {"state": state, "code": "c"})

    issued = anonymous_client.cookies[settings.SESSION_COOKIE_NAME].value
    assert issued and issued != planted
    assert not Session.objects.filter(token_hash=hash_token(planted)).exists()


@respx.mock
def test_the_upsert_conflicts_on_email_not_on_google_sub(
    anonymous_client: Client, user: User
) -> None:
    """A pre-existing row — the dev user, the eval user — gains its Google
    identity on first login rather than duplicating the account."""
    state, nonce = start_login(anonymous_client)
    mount(google.token_response(google.id_token(nonce=nonce, email=user.email)))

    anonymous_client.get(CALLBACK, {"state": state, "code": "c"})

    assert User.objects.count() == 1
    user.refresh_from_db()
    assert user.google_sub == "google-sub-1"
    assert user.name == "A Person"
    assert user.avatar_url == "https://example.test/avatar.png"
