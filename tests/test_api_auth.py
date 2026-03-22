"""Who the API thinks is calling, and the two endpoints that report it.

Resolution is session cookie **or** static bearer, never one falling back to the
other, and the bearer is deliberately not a person: it is admin, and it is a
machine, because write approvals later need that difference.
"""

from __future__ import annotations

import uuid

import pytest
from django.test import Client
from django.test.utils import override_settings

from cortex.api.auth import AuthUser, CortexAuth
from cortex.keys.service import build_key_service
from cortex.models import AgentRun, Conversation, User

pytestmark = pytest.mark.django_db

TOKEN = "operator-token-abc123"

with_token = override_settings(AUTH_API_TOKEN=TOKEN)


def resolve(client: Client, path: str = "/api/auth/me", **extra: str) -> AuthUser | None:
    """Run the auth callable over a real request the test client built."""
    request = client.request(**{"PATH_INFO": path, "REQUEST_METHOD": "GET", **extra}).wsgi_request
    return CortexAuth()(request)


# ------------------------------------------------------------- resolution --


def test_a_valid_session_authenticates(api_client: Client, user: User) -> None:
    response = api_client.get("/api/auth/me")

    assert response.status_code == 200
    assert response.json()["email"] == user.email


def test_no_credential_at_all_is_unauthorized(anonymous_client: Client) -> None:
    response = anonymous_client.get("/api/auth/me")

    assert response.status_code == 401
    assert response.json() == {"error": "unauthorized"}


@with_token
def test_a_valid_bearer_authenticates_as_the_dev_user_as_admin_and_as_a_machine(
    anonymous_client: Client, dev_user_email: str
) -> None:
    response = anonymous_client.get("/api/auth/me", headers={"Authorization": f"Bearer {TOKEN}"})

    assert response.status_code == 200
    assert response.json()["email"] == dev_user_email
    caller = resolve(anonymous_client, HTTP_AUTHORIZATION=f"Bearer {TOKEN}")
    assert caller is not None
    assert caller.is_admin is True
    assert caller.is_machine is True


@with_token
def test_a_session_is_never_a_machine(api_client: Client) -> None:
    caller = resolve(api_client)

    assert caller is not None
    assert caller.is_machine is False


@with_token
def test_a_present_but_wrong_authorization_header_never_falls_back_to_the_cookie(
    api_client: Client,
) -> None:
    """A caller who presented a credential gets it judged, rather than quietly
    being let in on a different one."""
    response = api_client.get("/api/auth/me", headers={"Authorization": "Bearer wrong-token"})

    assert response.status_code == 401
    assert response.json() == {"error": "unauthorized"}


@with_token
@pytest.mark.parametrize("header", ["", "Token " + TOKEN, "Bearer", "bearer " + TOKEN])
def test_a_malformed_authorization_header_is_unauthorized(
    anonymous_client: Client, header: str
) -> None:
    response = anonymous_client.get("/api/auth/me", headers={"Authorization": header})

    assert response.status_code == 401


@override_settings(AUTH_API_TOKEN="")
def test_an_empty_configured_token_makes_every_bearer_unauthorized(
    anonymous_client: Client,
) -> None:
    for presented in ("", "anything", TOKEN):
        response = anonymous_client.get(
            "/api/auth/me", headers={"Authorization": f"Bearer {presented}"}
        )
        assert response.status_code == 401


def test_a_session_for_a_deleted_user_is_unauthorized(api_client: Client, user: User) -> None:
    """Unknown, revoked and expired are indistinguishable by design."""
    user.delete()

    assert api_client.get("/api/auth/me").status_code == 401


@pytest.mark.parametrize("path", ["/api/auth/google/login", "/api/auth/google/callback"])
def test_the_sign_in_endpoints_are_reachable_unauthenticated(
    anonymous_client: Client, path: str
) -> None:
    """They exist to create what the auth callable checks for."""
    assert anonymous_client.get(path).status_code != 401


def test_options_is_never_unauthorized(anonymous_client: Client) -> None:
    """A 401 to OPTIONS breaks every browser call at once."""
    response = anonymous_client.options("/api/chat", headers={"Origin": "http://localhost:3000"})

    assert response.status_code == 204


# ------------------------------------------------------------------- /me ----


def test_me_omits_the_provider_and_reports_no_key_when_none_is_stored(
    api_client: Client, user: User
) -> None:
    body = api_client.get("/api/auth/me").json()

    assert body == {
        "email": user.email,
        "name": "",
        "avatar_url": "",
        "has_llm_key": False,
    }
    assert "provider" not in body


def test_me_sends_empty_strings_not_nulls_for_a_user_without_a_profile(
    api_client: Client,
) -> None:
    body = api_client.get("/api/auth/me").json()

    assert body["name"] == ""
    assert body["avatar_url"] == ""


def test_me_reports_the_provider_once_a_key_is_stored(api_client: Client, user: User) -> None:
    build_key_service().save(user.id, "openai", "sk-abcdefghijkl")
    user.name, user.avatar_url = "A Person", "https://example.test/a.png"
    user.save()

    body = api_client.get("/api/auth/me").json()

    assert body == {
        "email": user.email,
        "name": "A Person",
        "avatar_url": "https://example.test/a.png",
        "has_llm_key": True,
        "provider": "openai",
    }


# --------------------------------------------------------------- logout ----


def test_logout_revokes_the_session_and_expires_the_cookie(api_client: Client) -> None:
    response = api_client.post("/api/auth/logout")

    assert response.status_code == 204
    assert api_client.get("/api/auth/me").status_code == 401


def test_logout_needs_a_caller(anonymous_client: Client) -> None:
    assert anonymous_client.post("/api/auth/logout").status_code == 401


# ------------------------------------------------------- ownership sweep ----


@pytest.fixture
def foreign_run(other_user: User) -> AgentRun:
    conversation = Conversation.objects.create(user=other_user, title="theirs")
    return AgentRun.objects.create(conversation=conversation, query="q", status="completed")


@pytest.mark.parametrize(
    "template",
    [
        "/api/runs/{run}",
        "/api/runs/{run}/trace",
        "/api/conversations/{conversation}/messages",
    ],
)
def test_a_second_user_gets_a_not_found_never_a_forbidden(
    api_client: Client, foreign_run: AgentRun, template: str
) -> None:
    """404, not 403: a 403 would confirm the id exists."""
    path = template.format(run=foreign_run.id, conversation=foreign_run.conversation_id)

    response = api_client.get(path)

    assert response.status_code == 404


@pytest.mark.parametrize(
    "template",
    [
        "/api/runs/{id}",
        "/api/runs/{id}/trace",
        "/api/conversations/{id}/messages",
    ],
)
def test_an_id_that_exists_nowhere_is_also_a_not_found(api_client: Client, template: str) -> None:
    response = api_client.get(template.format(id=uuid.uuid4()))

    assert response.status_code == 404
