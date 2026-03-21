"""Connecting a Gmail mailbox.

The permission to send mail as somebody is the sharpest thing this server ever
asks for, so the assertions are mostly about the two ways it must not be
acquired: a consent screen that never named it, and a callback that says it was
granted when the grant does not carry it.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any
from urllib.parse import parse_qs, urlparse

import pytest
import respx
from django.test import Client
from django.test.utils import override_settings

from cortex import auth as oauth
from cortex.auth import oidc as oidc_module
from cortex.connections import ConnectionService, GmailCredentials
from cortex.keys.cipher import build_cipher
from cortex.models import User, UserConnection
from cortex.tools.gmail import API_BASE_URL, PROFILE_PATH, SCOPE_READONLY, SCOPE_SEND
from tests import fakegoogle as google

pytestmark = pytest.mark.django_db

CONNECT = "/api/connections/gmail/connect"
CALLBACK = "/api/connections/gmail/callback"
FRONTEND = "http://localhost:3000"
MAILBOX = "person@example.com"

settings_for_google = override_settings(
    GOOGLE_OAUTH_CLIENT_ID=google.CLIENT_ID,
    GOOGLE_OAUTH_CLIENT_SECRET=google.CLIENT_SECRET,
    FRONTEND_ORIGIN=FRONTEND,
    API_PUBLIC_URL="http://localhost:8000",
)


@pytest.fixture(autouse=True)
def _fake_google(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(oidc_module, "GOOGLE_AUTH_URL", google.AUTH_URL)
    monkeypatch.setattr(oidc_module, "GOOGLE_TOKEN_URL", google.TOKEN_URL)
    with settings_for_google:
        yield


@pytest.fixture
def service() -> ConnectionService:
    return ConnectionService(build_cipher(), ["gmail"])


def start(client: Client, query: str = "") -> str:
    """Run the connect leg and return the state the cookie holds."""
    client.get(CONNECT + query)
    return str(client.cookies[oauth.CONNECT_STATE_COOKIE_NAME].value).split(".")[0]


def mount(**extra: Any) -> None:
    """A fake Google token endpoint and a mailbox that answers its own profile."""
    body = {
        "access_token": "fake-access",
        "refresh_token": "refresh-1",
        "token_type": "Bearer",
        "expires_in": 3600,
        "scope": SCOPE_READONLY,
        **extra,
    }
    respx.post(google.TOKEN_URL).respond(json=body)
    respx.get(API_BASE_URL + PROFILE_PATH).respond(json={"emailAddress": MAILBOX})


def stored(user: User, service: ConnectionService) -> GmailCredentials:
    return service.load(user.id, "gmail", GmailCredentials)


# --------------------------------------------------------------- connect ----


def test_connecting_asks_only_to_read(api_client: Client) -> None:
    response = api_client.get(CONNECT)

    assert response.status_code == 302
    query = parse_qs(urlparse(response["Location"]).query)
    assert query["scope"] == [SCOPE_READONLY]
    assert query["access_type"] == ["offline"]
    assert query["prompt"] == ["consent"]
    assert query["code_challenge_method"] == ["S256"]
    assert query["redirect_uri"] == ["http://localhost:8000/api/connections/gmail/callback"]
    # No nonce: this flow issues no ID token.
    assert "nonce" not in query


def test_turning_writes_on_asks_for_both_scopes(api_client: Client) -> None:
    """Both, not just send: Google's grant replaces the previous one, so asking
    for send alone would produce a token that can no longer read."""
    response = api_client.get(CONNECT + "?writes=1")

    assert parse_qs(urlparse(response["Location"]).query)["scope"] == [
        f"{SCOPE_READONLY} {SCOPE_SEND}"
    ]


def test_the_intent_lives_in_the_cookie(api_client: Client) -> None:
    api_client.get(CONNECT)
    assert api_client.cookies[oauth.CONNECT_STATE_COOKIE_NAME].value.endswith(".read")

    api_client.get(CONNECT + "?writes=1")
    assert api_client.cookies[oauth.CONNECT_STATE_COOKIE_NAME].value.endswith(".write")


def test_the_connect_cookie_cannot_collide_with_the_sign_in_one(api_client: Client) -> None:
    cookie = api_client.get(CONNECT).cookies[oauth.CONNECT_STATE_COOKIE_NAME]

    assert cookie["path"] == "/api/connections"
    assert cookie["path"] != oauth.STATE_COOKIE_PATH
    assert cookie["httponly"]


# -------------------------------------------------------------- callback ----


@respx.mock
def test_the_happy_path_stores_the_refresh_token_and_the_mailbox(
    api_client: Client, user: User, service: ConnectionService
) -> None:
    state = start(api_client)
    mount()

    response = api_client.get(CALLBACK, {"state": state, "code": "auth-code"})

    assert response.status_code == 302
    assert response["Location"] == f"{FRONTEND}/connections?connected=gmail"
    credentials = stored(user, service)
    assert credentials.refresh_token == "refresh-1"
    assert credentials.scopes == SCOPE_READONLY
    assert service.list(user.id)[0].identity == {"email": MAILBOX}
    row = UserConnection.objects.get(user=user, source="gmail")
    assert b"refresh-1" not in bytes(row.credentials_ciphertext)


@respx.mock
def test_a_wrong_state_is_rejected(api_client: Client, user: User) -> None:
    start(api_client)
    mount()

    response = api_client.get(CALLBACK, {"state": "not-the-state", "code": "auth-code"})

    assert response.status_code == 400
    assert "mismatch" in response.json()["error"]
    assert not UserConnection.objects.exists()


def test_a_missing_cookie_is_a_bad_request_with_instructions(api_client: Client) -> None:
    response = api_client.get(CALLBACK, {"state": "s", "code": "c"})

    assert response.status_code == 400
    assert "start again from the Connections page" in response.json()["error"]


@respx.mock
def test_a_declined_consent_bounces_to_the_connections_page(api_client: Client) -> None:
    state = start(api_client)

    response = api_client.get(CALLBACK, {"state": state, "error": "access_denied"})

    assert response.status_code == 302
    assert response["Location"] == f"{FRONTEND}/connections?error=access_denied"
    assert not UserConnection.objects.exists()


@respx.mock
def test_an_exchange_with_no_refresh_token_is_reported(api_client: Client) -> None:
    state = start(api_client)
    respx.post(google.TOKEN_URL).respond(
        json={"access_token": "a", "token_type": "Bearer", "expires_in": 3600}
    )

    response = api_client.get(CALLBACK, {"state": state, "code": "auth-code"})

    assert response["Location"] == f"{FRONTEND}/connections?error=no_refresh_token"
    assert not UserConnection.objects.exists()


@respx.mock
def test_a_mailbox_that_cannot_be_read_is_never_stored(api_client: Client) -> None:
    state = start(api_client)
    mount()
    respx.get(API_BASE_URL + PROFILE_PATH).respond(403, json={"error": {"message": "no"}})

    response = api_client.get(CALLBACK, {"state": state, "code": "auth-code"})

    assert response["Location"] == f"{FRONTEND}/connections?error=gmail_validation_failed"
    assert not UserConnection.objects.exists()


# ----------------------------------------------------------------- writes ----


@respx.mock
def test_a_write_consent_that_granted_send_enables_writes(
    api_client: Client, user: User, service: ConnectionService
) -> None:
    state = start(api_client, "?writes=1")
    mount(scope=f"{SCOPE_READONLY} {SCOPE_SEND}")

    response = api_client.get(CALLBACK, {"state": state, "code": "auth-code"})

    assert response["Location"] == f"{FRONTEND}/connections?writes_enabled=gmail"
    assert service.list(user.id)[0].writes_enabled is True


@respx.mock
def test_a_write_consent_without_send_leaves_the_flag_untouched(
    api_client: Client, user: User, service: ConnectionService
) -> None:
    state = start(api_client, "?writes=1")
    mount(scope=SCOPE_READONLY)

    response = api_client.get(CALLBACK, {"state": state, "code": "auth-code"})

    assert response["Location"] == f"{FRONTEND}/connections?error=gmail_send_not_granted"
    assert service.list(user.id)[0].writes_enabled is False


@respx.mock
def test_a_callback_cannot_talk_itself_into_a_broader_grant(
    api_client: Client, user: User, service: ConnectionService
) -> None:
    """The cookie says read. Even a grant that carries send must not flip the
    flag — the intent belongs to the request that started the flow."""
    state = start(api_client)
    mount(scope=f"{SCOPE_READONLY} {SCOPE_SEND}")

    response = api_client.get(CALLBACK, {"state": state, "code": "auth-code"})

    assert response["Location"] == f"{FRONTEND}/connections?connected=gmail"
    assert service.list(user.id)[0].writes_enabled is False


@respx.mock
def test_a_read_only_reconnect_withdraws_a_previous_send_capability(
    api_client: Client, user: User, service: ConnectionService
) -> None:
    """A reconnect replaces the previous grant, so a connection that could send a
    moment ago may no longer be able to; the flag has to follow."""
    service.save(
        user.id,
        "gmail",
        GmailCredentials(refresh_token="old", scopes=f"{SCOPE_READONLY} {SCOPE_SEND}"),
        {"email": MAILBOX},
    )
    service.set_writes_enabled(user.id, "gmail", True)

    state = start(api_client)
    mount(scope=SCOPE_READONLY)
    api_client.get(CALLBACK, {"state": state, "code": "auth-code"})

    assert service.list(user.id)[0].writes_enabled is False


@respx.mock
def test_an_older_two_part_cookie_defaults_to_read(
    api_client: Client, user: User, service: ConnectionService
) -> None:
    """A flow still in flight when this shipped. The narrower intent is the only
    safe direction to be wrong in."""
    state = start(api_client, "?writes=1")
    verifier = str(api_client.cookies[oauth.CONNECT_STATE_COOKIE_NAME].value).split(".")[1]
    api_client.cookies[oauth.CONNECT_STATE_COOKIE_NAME] = f"{state}.{verifier}"
    mount(scope=f"{SCOPE_READONLY} {SCOPE_SEND}")

    response = api_client.get(CALLBACK, {"state": state, "code": "auth-code"})

    assert response["Location"] == f"{FRONTEND}/connections?connected=gmail"
    assert service.list(user.id)[0].writes_enabled is False


def test_the_callback_needs_a_signed_in_caller(anonymous_client: Client) -> None:
    assert anonymous_client.get(CALLBACK, {"state": "s", "code": "c"}).status_code == 401
