"""Behaviour the Go backend gained after the first port, now matched here."""

from __future__ import annotations

from datetime import timedelta

import pytest
from django.test import Client
from django.test.utils import override_settings
from django.utils import timezone

from cortex import auth
from cortex.models import AgentRun, Conversation, User

pytestmark = pytest.mark.django_db

FRONTEND = "http://localhost:3000"


# ----------------------------------------------------- active_run_id --


def conversation_with_run(user: User, status: str, age: timedelta = timedelta()) -> AgentRun:
    conversation = Conversation.objects.create(user=user, title="q")
    run = AgentRun.objects.create(conversation=conversation, query="q", status=status)
    AgentRun.objects.filter(id=run.id).update(created_at=timezone.now() - age)
    return run


def by_id(api_client: Client) -> dict[str, dict[str, object]]:
    return {c["id"]: c for c in api_client.get("/api/conversations").json()}


def test_a_conversation_still_being_worked_on_names_its_run(api_client: Client, user: User) -> None:
    run = conversation_with_run(user, "running")
    assert by_id(api_client)[str(run.conversation_id)]["active_run_id"] == str(run.id)


def test_a_finished_conversation_omits_the_field_rather_than_sending_null(
    api_client: Client, user: User
) -> None:
    run = conversation_with_run(user, "completed")
    row = by_id(api_client)[str(run.conversation_id)]
    assert "active_run_id" not in row
    assert "title" in row  # title stays null-or-string, never omitted


def test_a_run_left_pending_for_half_an_hour_no_longer_counts(
    api_client: Client, user: User
) -> None:
    run = conversation_with_run(user, "pending", age=timedelta(minutes=31))
    assert "active_run_id" not in by_id(api_client)[str(run.conversation_id)]


def test_a_run_awaiting_approval_counts_however_old(api_client: Client, user: User) -> None:
    run = conversation_with_run(user, "awaiting_approval", age=timedelta(days=2))
    assert by_id(api_client)[str(run.conversation_id)]["active_run_id"] == str(run.id)


def test_the_newest_active_run_wins(api_client: Client, user: User) -> None:
    old = conversation_with_run(user, "awaiting_approval", age=timedelta(minutes=5))
    new = AgentRun.objects.create(conversation_id=old.conversation_id, query="q", status="running")
    assert by_id(api_client)[str(old.conversation_id)]["active_run_id"] == str(new.id)


# ------------------------------------------------- connections fields --


@pytest.mark.parametrize(("key", "expected"), [("", False), ("sk-x", True)])
def test_indexing_needs_the_servers_own_key(api_client: Client, key: str, expected: bool) -> None:
    with override_settings(OPENAI_API_KEY=key, DEMO_JIRA=True):
        assert api_client.get("/api/connections").json()["indexing_available"] is expected


def test_one_click_names_every_source(api_client: Client) -> None:
    one_click = api_client.get("/api/connections").json()["one_click"]
    assert set(one_click) == {"jira", "notion", "gmail"}
    assert one_click["gmail"] is True


# ------------------------------------------------- cross-site refusal --


@override_settings(FRONTEND_ORIGIN=FRONTEND)
def test_another_site_cannot_sign_someone_out(api_client: Client) -> None:
    response = api_client.post("/api/auth/logout", HTTP_ORIGIN="https://evil.example")
    assert response.status_code == 403
    assert response.json() == {"error": "cross-origin request refused"}


@override_settings(FRONTEND_ORIGIN=FRONTEND)
def test_the_frontend_itself_can(api_client: Client) -> None:
    assert api_client.post("/api/auth/logout", HTTP_ORIGIN=FRONTEND).status_code == 204


@override_settings(FRONTEND_ORIGIN=FRONTEND)
def test_reads_and_non_browser_callers_are_left_to_auth(api_client: Client) -> None:
    assert (
        api_client.get("/api/conversations", HTTP_ORIGIN="https://evil.example").status_code == 200
    )
    assert api_client.post("/api/auth/logout").status_code == 204


# ---------------------------------------------------- API_BROWSER_URL --


def test_oauth_redirects_go_through_the_proxy_when_one_fronts_the_api() -> None:
    with override_settings(
        API_PUBLIC_URL="https://api.example", API_BROWSER_URL="https://app.example"
    ):
        assert auth.login_redirect_uri() == "https://app.example/api/auth/google/callback"
        assert auth.connect_redirect_uri() == "https://app.example/api/connections/gmail/callback"


def test_without_a_proxy_redirects_use_the_public_url() -> None:
    with override_settings(API_PUBLIC_URL="https://api.example", API_BROWSER_URL=""):
        assert auth.login_redirect_uri() == "https://api.example/api/auth/google/callback"
