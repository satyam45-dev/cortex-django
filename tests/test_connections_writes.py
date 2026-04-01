"""Granting and revoking write capability, and the registry gating it decides.

The structural property under test: a run whose owner has not explicitly enabled
writes for a source has no write tool in its registry at all — not a disabled
one, not one that refuses. Absent. The model cannot name a tool that is not in
its tool list.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import pytest
import respx
from django.test import Client
from django.test.utils import override_settings

from cortex.auth import oidc as oidc_module
from cortex.connections import (
    ConnectionService,
    GmailCredentials,
    JiraCredentials,
    NotionCredentials,
)
from cortex.connections.registry import RegistryBuilder
from cortex.keys.cipher import build_cipher
from cortex.models import User
from cortex.tools import Registry
from cortex.tools.gmail.oauth import SCOPE_READONLY, SCOPE_SEND
from tests import fakegoogle as google

pytestmark = pytest.mark.django_db

JSON = "application/json"
SITE = "https://demo.atlassian.net"
PERMISSIONS_PATH = "/rest/api/3/mypermissions"

settings_for_google = override_settings(
    GOOGLE_OAUTH_CLIENT_ID=google.CLIENT_ID,
    GOOGLE_OAUTH_CLIENT_SECRET=google.CLIENT_SECRET,
)


@pytest.fixture
def service() -> ConnectionService:
    return ConnectionService(build_cipher(), ["gmail", "jira", "notion"])


@pytest.fixture
def builder(service: ConnectionService) -> RegistryBuilder:
    from tests.stubtools import StubTool

    return RegistryBuilder(service, Registry(StubTool(name="search_knowledge_base")))


@pytest.fixture(autouse=True)
def _use_test_builder(monkeypatch: pytest.MonkeyPatch, builder: RegistryBuilder) -> Iterator[None]:
    """The handler resolves the process-wide builder; point it at one whose
    connection service is this test's."""
    from cortex.api import connection_writes as module

    monkeypatch.setattr(module, "build_registry_builder", lambda: builder)
    yield


@pytest.fixture(autouse=True)
def _fake_google(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(oidc_module, "GOOGLE_TOKEN_URL", google.TOKEN_URL)
    with settings_for_google:
        yield


def toggle(client: Client, source: str, enabled: bool, content_type: str = JSON) -> Any:
    return client.put(
        f"/api/connections/{source}/writes",
        data=json.dumps({"enabled": enabled}),
        content_type=content_type,
    )


def connect_jira(service: ConnectionService, user: User) -> None:
    service.save(
        user.id,
        "jira",
        JiraCredentials(base_url=SITE, email="a@b.test", api_token="t"),
        {"site_url": SITE},
    )


def connect_gmail(service: ConnectionService, user: User, scopes: str) -> None:
    service.save(
        user.id,
        "gmail",
        GmailCredentials(refresh_token="r", scopes=scopes),
        {"email": "me@x.test"},
    )


def permissions(granted: dict[str, bool]) -> Any:
    return {"permissions": {key: {"havePermission": have} for key, have in granted.items()}}


ALL_GRANTED = permissions(
    {
        "CREATE_ISSUES": True,
        "EDIT_ISSUES": True,
        "ADD_COMMENTS": True,
        "TRANSITION_ISSUES": True,
    }
)


# ------------------------------------------------------------- the endpoint --


def test_demo_mode_is_refused_outright(
    api_client: Client, service: ConnectionService, user: User
) -> None:
    """The demo workspace is a real Jira site and a real mailbox belonging to a
    real person."""
    service.set_use_demo(user.id, True)

    response = toggle(api_client, "jira", True)

    assert response.status_code == 409
    assert "demo workspace" in response.json()["error"]


def test_an_unconnected_source_is_a_404(
    api_client: Client, service: ConnectionService, user: User
) -> None:
    connect_jira(service, user)
    response = toggle(api_client, "notion", True)

    assert response.status_code == 404
    assert response.json() == {"error": "no connection for that source"}


def test_an_unknown_source_is_a_400(api_client: Client) -> None:
    response = toggle(api_client, "slack", True)
    assert response.status_code == 400
    assert response.json() == {"error": "unknown source"}


def test_a_missing_content_type_is_a_415(
    api_client: Client, service: ConnectionService, user: User
) -> None:
    connect_jira(service, user)
    response = api_client.put(
        "/api/connections/jira/writes",
        data="enabled=1",
        content_type="application/x-www-form-urlencoded",
    )
    assert response.status_code == 415


def test_the_operator_token_cannot_switch_writes_on(
    client: Client, service: ConnectionService, user: User, settings: Any
) -> None:
    """A token holder who could switch writes on has done most of the work of
    sending mail as the owner."""
    connect_jira(service, user)
    settings.AUTH_API_TOKEN = "operator-token"

    response = client.put(
        "/api/connections/jira/writes",
        data=json.dumps({"enabled": True}),
        content_type=JSON,
        HTTP_AUTHORIZATION="Bearer operator-token",
    )

    assert response.status_code == 403
    assert "signed-in person" in response.json()["error"]


@respx.mock
def test_jira_with_every_permission_succeeds_and_answers_with_the_overview(
    api_client: Client, service: ConnectionService, user: User
) -> None:
    connect_jira(service, user)
    respx.get(f"{SITE}{PERMISSIONS_PATH}").respond(json=ALL_GRANTED)

    response = toggle(api_client, "jira", True)

    assert response.status_code == 200
    body = response.json()
    # The full connections overview, so the page re-renders without a second
    # request.
    assert set(body["sources"]) == {"jira", "notion", "gmail"}
    assert body["sources"]["jira"]["writes_enabled"] is True


@respx.mock
def test_jira_missing_a_permission_is_a_409_naming_it(
    api_client: Client, service: ConnectionService, user: User
) -> None:
    connect_jira(service, user)
    respx.get(f"{SITE}{PERMISSIONS_PATH}").respond(
        json=permissions(
            {
                "CREATE_ISSUES": True,
                "EDIT_ISSUES": False,
                "ADD_COMMENTS": True,
                "TRANSITION_ISSUES": True,
            }
        )
    )

    response = toggle(api_client, "jira", True)

    assert response.status_code == 409
    assert "EDIT_ISSUES" in response.json()["error"]
    assert "site admin" in response.json()["error"]
    assert service.list(user.id)[0].writes_enabled is False


@respx.mock
def test_an_unreachable_jira_is_a_502_not_a_refusal(
    api_client: Client, service: ConnectionService, user: User
) -> None:
    """Unreachable right now is not the same as unauthorized."""
    connect_jira(service, user)
    respx.get(f"{SITE}{PERMISSIONS_PATH}").respond(503, json={"errorMessages": ["down"]})

    response = toggle(api_client, "jira", True)

    assert response.status_code == 502
    assert response.json()["error"] == (
        "could not confirm this connection can perform writes — try again in a moment"
    )


def test_gmail_without_the_send_scope_points_at_the_reconnect_flow(
    api_client: Client, service: ConnectionService, user: User
) -> None:
    """Sending needs a scope only a fresh consent screen can grant."""
    connect_gmail(service, user, scopes=SCOPE_READONLY)

    response = toggle(api_client, "gmail", True)

    assert response.status_code == 409
    assert "Reconnect Gmail" in response.json()["error"]


def test_gmail_with_the_send_scope_succeeds(
    api_client: Client, service: ConnectionService, user: User
) -> None:
    connect_gmail(service, user, scopes=f"{SCOPE_READONLY} {SCOPE_SEND}")

    response = toggle(api_client, "gmail", True)

    assert response.status_code == 200
    assert response.json()["sources"]["gmail"]["writes_enabled"] is True


@respx.mock
def test_notion_succeeds_with_no_upstream_capability_call(
    api_client: Client, service: ConnectionService, user: User
) -> None:
    """Notion exposes no endpoint reporting an integration's capabilities, and
    attempting a real write to find out would be the exact unattended side
    effect the gate exists to prevent."""
    service.save(user.id, "notion", NotionCredentials(token="ntn_x"), {"bot_name": "Cortex"})

    response = toggle(api_client, "notion", True)

    assert response.status_code == 200
    assert response.json()["sources"]["notion"]["writes_enabled"] is True
    assert respx.calls.call_count == 0


@respx.mock
def test_disabling_succeeds_even_when_the_upstream_is_unreachable(
    api_client: Client, service: ConnectionService, user: User
) -> None:
    """Revoking permission must never depend on an upstream being reachable."""
    connect_jira(service, user)
    service.set_writes_enabled(user.id, "jira", True)
    respx.get(f"{SITE}{PERMISSIONS_PATH}").mock(side_effect=AssertionError("no call expected"))

    response = toggle(api_client, "jira", False)

    assert response.status_code == 200
    assert response.json()["sources"]["jira"]["writes_enabled"] is False


# ----------------------------------------------------------- registry gating --


def test_with_writes_off_the_registry_holds_no_write_tool(
    builder: RegistryBuilder, service: ConnectionService, user: User
) -> None:
    connect_jira(service, user)

    registry, _ = builder.for_user(user.id)
    assert registry.write_names() == []
    assert len(builder.writers_for_user(user.id)) == 0


def test_flipping_the_flag_adds_both_halves(
    builder: RegistryBuilder, service: ConnectionService, user: User
) -> None:
    connect_jira(service, user)
    service.set_writes_enabled(user.id, "jira", True)

    registry, _ = builder.for_user(user.id)
    assert sorted(registry.write_names()) == [
        "jira_add_comment",
        "jira_create_issue",
        "jira_transition_issue",
        "jira_update_issue",
    ]
    assert sorted(builder.writers_for_user(user.id).names()) == [
        "jira.add_comment",
        "jira.create_issue",
        "jira.transition_issue",
        "jira.update_issue",
    ]


@respx.mock
def test_a_gmail_token_without_the_send_scope_is_forced_off_at_build_time(
    builder: RegistryBuilder, service: ConnectionService, user: User
) -> None:
    """Reduced from the credential rather than trusted from the column: a token
    that never got the scope cannot send, whatever the flag says."""
    connect_gmail(service, user, scopes=SCOPE_READONLY)
    service.set_writes_enabled(user.id, "gmail", True)
    respx.post(google.TOKEN_URL).respond(json={"access_token": "a", "expires_in": 3600})

    registry, _ = builder.for_user(user.id)
    assert registry.write_names() == []
    assert len(builder.writers_for_user(user.id)) == 0


@respx.mock
def test_a_gmail_token_with_the_send_scope_registers_the_send_tool(
    builder: RegistryBuilder, service: ConnectionService, user: User
) -> None:
    connect_gmail(service, user, scopes=f"{SCOPE_READONLY} {SCOPE_SEND}")
    service.set_writes_enabled(user.id, "gmail", True)
    respx.post(google.TOKEN_URL).respond(json={"access_token": "a", "expires_in": 3600})

    registry, _ = builder.for_user(user.id)
    assert registry.write_names() == ["gmail_send_email"]
    assert builder.writers_for_user(user.id).names() == ["gmail.send"]


def test_a_demo_mode_run_has_no_writers_at_all(
    builder: RegistryBuilder, service: ConnectionService, user: User
) -> None:
    service.set_use_demo(user.id, True)
    assert len(builder.writers_for_user(user.id)) == 0
