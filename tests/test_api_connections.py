"""GET /api/connections and the two paste flows.

The fake Atlassian and Notion are `httpx.MockTransport`s handed to the client
the handler builds, so no test here reaches a real site. What the assertions are
actually about: the provider's own rejection reaches the user verbatim, and
nothing is stored when validation fails.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from typing import Any

import httpx
import pytest
from django.test import Client

from cortex.connections import (
    ConnectionService,
    GmailCredentials,
    JiraCredentials,
    NotionCredentials,
)
from cortex.keys.cipher import build_cipher
from cortex.models import User, UserConnection

pytestmark = pytest.mark.django_db

JSON = "application/json"
PATH = "/api/connections"
SITE = "https://demo.atlassian.net"
TOKEN = "atlassian-api-token-9f2c"
NOTION_TOKEN = "ntn_notion-secret-token"

Handler = Callable[[httpx.Request], httpx.Response]


@pytest.fixture
def service() -> ConnectionService:
    return ConnectionService(build_cipher(), ["gmail", "jira", "notion"])


@pytest.fixture(autouse=True)
def demo_workspace(settings: Any) -> None:
    """Pinned rather than inherited: the environment this suite loads has real
    demo credentials in it."""
    settings.DEMO_JIRA = True
    settings.DEMO_NOTION = True
    settings.DEMO_GMAIL = True


@pytest.fixture
def upstream(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[[Handler], None]]:
    """Route the client the handler builds at a scripted transport."""
    from cortex.api import connections as module

    installed: list[Handler] = [lambda request: httpx.Response(200, json={})]
    real = httpx.Client

    def fake_client(**kwargs: Any) -> httpx.Client:
        return real(transport=httpx.MockTransport(lambda r: installed[0](r)), **kwargs)

    monkeypatch.setattr(module.httpx, "Client", fake_client)

    def install(handler: Handler) -> None:
        installed[0] = handler

    yield install


def put(client: Client, path: str, body: object, content_type: str = JSON) -> Any:
    return client.put(path, data=json.dumps(body), content_type=content_type)


def jira_body(client: Client) -> Any:
    return put(
        client,
        f"{PATH}/jira",
        {"base_url": SITE, "email": "a@b.test", "api_token": TOKEN},
    )


# ------------------------------------------------------------------- GET ----


def test_all_three_source_keys_are_always_present(api_client: Client) -> None:
    body = api_client.get(PATH).json()

    assert set(body["sources"]) == {"jira", "notion", "gmail"}
    for status in body["sources"].values():
        # An absent source omits identity, updated_at and last_error entirely.
        assert status == {"status": "absent", "writes_enabled": False}


def test_a_new_account_is_in_no_mode_at_all(api_client: Client) -> None:
    body = api_client.get(PATH).json()

    assert body["mode"] == "none"
    assert body["use_demo_workspace"] is False
    assert body["demo_available"] is True
    assert body["demo_sources"] == ["gmail", "jira", "notion"]


def test_a_connected_source_reports_its_identity(
    api_client: Client, service: ConnectionService, user: User
) -> None:
    service.save(
        user.id,
        "jira",
        JiraCredentials(base_url=SITE, email="a@b.test", api_token=TOKEN),
        {"site_url": SITE, "account_name": "Satyam"},
    )

    body = api_client.get(PATH).json()

    assert body["mode"] == "user"
    jira = body["sources"]["jira"]
    assert jira["status"] == "connected"
    assert jira["identity"] == {"site_url": SITE, "account_name": "Satyam"}
    assert jira["updated_at"]
    assert jira["writes_enabled"] is False
    assert "last_error" not in jira
    assert TOKEN not in api_client.get(PATH).content.decode()


def test_an_errored_source_reports_its_reason_and_still_counts(
    api_client: Client, service: ConnectionService, user: User
) -> None:
    service.save(user.id, "gmail", GmailCredentials(refresh_token="r"), {"email": "a@b.test"})
    service.mark_error(user.id, "gmail", "the refresh token was revoked")

    body = api_client.get(PATH).json()

    assert body["sources"]["gmail"]["status"] == "error"
    assert body["sources"]["gmail"]["last_error"] == "the refresh token was revoked"
    # All-or-nothing: a broken credential never swaps real sources for demo data.
    assert body["mode"] == "user"


def test_the_demo_toggle_wins_over_connections(
    api_client: Client, service: ConnectionService, user: User
) -> None:
    service.save(user.id, "notion", NotionCredentials(token="t"), {})
    service.set_use_demo(user.id, True)

    body = api_client.get(PATH).json()

    assert body["mode"] == "demo"
    assert body["use_demo_workspace"] is True


def test_a_deployment_without_a_demo_advertises_nothing(api_client: Client, settings: Any) -> None:
    settings.DEMO_JIRA = settings.DEMO_NOTION = settings.DEMO_GMAIL = False

    body = api_client.get(PATH).json()

    assert body["demo_available"] is False
    assert "demo_sources" not in body


def test_one_users_connections_are_not_anothers(
    other_client: Client, service: ConnectionService, user: User
) -> None:
    service.save(user.id, "jira", JiraCredentials(base_url=SITE), {})

    body = other_client.get(PATH).json()
    assert body["mode"] == "none"
    assert body["sources"]["jira"]["status"] == "absent"


# ------------------------------------------------------------- PUT jira ----


def test_a_good_token_is_stored_encrypted(
    api_client: Client, user: User, upstream: Callable[[Handler], None]
) -> None:
    upstream(
        lambda request: httpx.Response(
            200, json={"accountId": "acc-1", "displayName": "Satyam", "emailAddress": "a@b.test"}
        )
    )

    response = jira_body(api_client)

    assert response.status_code == 200
    assert response.json() == {
        "status": "connected",
        "identity": {"site_url": SITE, "account_name": "Satyam", "email": "a@b.test"},
        "writes_enabled": False,
    }
    stored = UserConnection.objects.get(user=user, source="jira")
    assert TOKEN.encode() not in bytes(stored.credentials_ciphertext)


def test_atlassians_own_reason_comes_back_as_a_422(
    api_client: Client, user: User, upstream: Callable[[Handler], None]
) -> None:
    upstream(
        lambda request: httpx.Response(
            401, json={"errorMessages": ["Client must be authenticated to access this resource."]}
        )
    )

    response = jira_body(api_client)

    assert response.status_code == 422
    assert "Client must be authenticated" in response.json()["error"]
    assert not UserConnection.objects.filter(user=user).exists()


def test_an_unreachable_site_is_a_bad_gateway_and_stores_nothing(
    api_client: Client, user: User, upstream: Callable[[Handler], None]
) -> None:
    def unreachable(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("name or service not known")

    upstream(unreachable)

    response = jira_body(api_client)

    assert response.status_code == 502
    assert "could not reach your Jira site" in response.json()["error"]
    assert not UserConnection.objects.filter(user=user).exists()


@pytest.mark.parametrize(
    ("body", "fragment"),
    [
        ({"base_url": "http://evil.test", "email": "a@b", "api_token": "t"}, "must use https"),
        ({"base_url": SITE, "email": "", "api_token": "t"}, "email and api_token are required"),
        ({"base_url": SITE, "email": "a@b", "api_token": ""}, "email and api_token are required"),
    ],
)
def test_a_refused_paste_never_reaches_the_provider(
    api_client: Client, user: User, body: dict[str, str], fragment: str
) -> None:
    """No `upstream` fixture here on purpose: a request that got as far as a
    live call would fail with a connection error rather than a 422."""
    response = put(api_client, f"{PATH}/jira", body)

    assert response.status_code == 422
    assert fragment in response.json()["error"]
    assert not UserConnection.objects.filter(user=user).exists()


# ----------------------------------------------------------- PUT notion ----


def test_a_good_notion_token_is_stored(
    api_client: Client, user: User, upstream: Callable[[Handler], None]
) -> None:
    upstream(
        lambda request: httpx.Response(
            200, json={"name": "Cortex", "bot": {"workspace_name": "Travafa"}}
        )
    )

    response = put(api_client, f"{PATH}/notion", {"token": NOTION_TOKEN})

    assert response.status_code == 200
    assert response.json() == {
        "status": "connected",
        "identity": {"bot_name": "Cortex", "workspace_name": "Travafa"},
        "writes_enabled": False,
    }
    stored = UserConnection.objects.get(user=user, source="notion")
    assert NOTION_TOKEN.encode() not in bytes(stored.credentials_ciphertext)


def test_notions_own_reason_comes_back_as_a_422(
    api_client: Client, user: User, upstream: Callable[[Handler], None]
) -> None:
    upstream(
        lambda request: httpx.Response(
            401, json={"code": "unauthorized", "message": "API token is invalid."}
        )
    )

    response = put(api_client, f"{PATH}/notion", {"token": NOTION_TOKEN})

    assert response.status_code == 422
    assert "API token is invalid." in response.json()["error"]
    assert not UserConnection.objects.filter(user=user).exists()


def test_a_blank_notion_token_is_refused(api_client: Client, user: User) -> None:
    response = put(api_client, f"{PATH}/notion", {"token": "   "})

    assert response.status_code == 422
    assert response.json() == {"error": "token is required"}


def test_an_unreachable_notion_is_a_bad_gateway(
    api_client: Client, user: User, upstream: Callable[[Handler], None]
) -> None:
    def unreachable(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("network is unreachable")

    upstream(unreachable)

    response = put(api_client, f"{PATH}/notion", {"token": NOTION_TOKEN})

    assert response.status_code == 502
    assert not UserConnection.objects.filter(user=user).exists()


def test_reconnecting_clears_the_error_and_keeps_writes(
    api_client: Client, service: ConnectionService, user: User, upstream: Callable[[Handler], None]
) -> None:
    service.save(user.id, "notion", NotionCredentials(token="old"), {})
    service.set_writes_enabled(user.id, "notion", True)
    service.mark_error(user.id, "notion", "the integration was removed")
    upstream(lambda request: httpx.Response(200, json={"name": "Cortex"}))

    assert put(api_client, f"{PATH}/notion", {"token": NOTION_TOKEN}).status_code == 200

    info = service.list(user.id)[0]
    assert info.status == "active"
    assert info.last_error == ""
    assert info.writes_enabled is True


# --------------------------------------------------- mode and delete ----


def test_the_mode_endpoint_answers_with_the_whole_overview(api_client: Client, user: User) -> None:
    response = put(api_client, f"{PATH}/mode", {"use_demo_workspace": True})

    assert response.status_code == 200
    body = response.json()
    assert body["mode"] == "demo"
    assert body["use_demo_workspace"] is True
    assert set(body["sources"]) == {"jira", "notion", "gmail"}


def test_the_mode_endpoint_switches_the_demo_off_again(api_client: Client, user: User) -> None:
    put(api_client, f"{PATH}/mode", {"use_demo_workspace": True})

    body = put(api_client, f"{PATH}/mode", {"use_demo_workspace": False}).json()

    assert body["use_demo_workspace"] is False
    assert body["mode"] == "none"


def test_delete_removes_one_connection(
    api_client: Client, service: ConnectionService, user: User
) -> None:
    service.save(user.id, "jira", JiraCredentials(base_url=SITE), {})

    assert api_client.delete(f"{PATH}/jira").status_code == 204
    assert service.list(user.id) == []


def test_deleting_nothing_is_a_not_found(api_client: Client, user: User) -> None:
    response = api_client.delete(f"{PATH}/jira")

    assert response.status_code == 404
    assert response.json() == {"error": "no connection on file"}


def test_an_unknown_source_name_is_a_not_found(api_client: Client, user: User) -> None:
    response = api_client.delete(f"{PATH}/slack")

    assert response.status_code == 404
    assert response.json() == {"error": "unknown source"}


def test_the_mode_route_cannot_be_deleted(api_client: Client, user: User) -> None:
    """A named Go/Django divergence, and the only one in this file.

    chi routed DELETE /connections/mode through the {source} handler, which
    answered 404 "unknown source". Django resolves by path before method, so the
    concrete `mode` route answers 405 instead. The route is unreachable either
    way and no client calls it; what matters is that it deletes nothing.
    """
    assert api_client.delete(f"{PATH}/mode").status_code == 405


def test_one_user_cannot_delete_anothers_connection(
    other_client: Client, service: ConnectionService, user: User
) -> None:
    service.save(user.id, "jira", JiraCredentials(base_url=SITE), {})

    assert other_client.delete(f"{PATH}/jira").status_code == 404
    assert len(service.list(user.id)) == 1
