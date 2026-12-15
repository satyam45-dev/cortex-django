"""One-click Jira and Notion connect, and OAuth Jira connections in runs."""

from __future__ import annotations

import json
from urllib.parse import parse_qs, urlparse
from uuid import UUID

import httpx
import pytest
import respx
from django.test import Client
from django.test.utils import override_settings

from cortex.agent import NoUsableSources
from cortex.auth import browser_origin
from cortex.connections import oauthapps
from cortex.connections.registry import RegistryBuilder
from cortex.connections.service import ConnectionService, JiraCredentials
from cortex.keys.cipher import build_cipher
from cortex.models import User, UserConnection

pytestmark = [
    pytest.mark.django_db,
    pytest.mark.usefixtures("apps_configured"),
]

CLOUD = "cloud-1"
SITE = "https://acme.atlassian.net"
GATEWAY = f"{oauthapps.ATLASSIAN_API_URL}/ex/jira/{CLOUD}"


@pytest.fixture
def apps_configured():  # type: ignore[no-untyped-def]
    with override_settings(
        ATLASSIAN_OAUTH_CLIENT_ID="aid",
        ATLASSIAN_OAUTH_CLIENT_SECRET="asecret",
        NOTION_OAUTH_CLIENT_ID="nid",
        NOTION_OAUTH_CLIENT_SECRET="nsecret",
    ):
        yield


def service() -> ConnectionService:
    return ConnectionService(build_cipher(), [])


def start(client: Client, source: str) -> str:
    """Begin a connect and return the state the browser now carries."""
    response = client.get(f"/api/connections/{source}/connect")
    assert response.status_code == 302
    return parse_qs(urlparse(response["Location"]).query)["state"][0]


def banner(response: httpx.Response | object) -> str:
    return str(urlparse(response["Location"]).query)  # type: ignore[index]


# --------------------------------------------------------------- consent --


def test_jira_consent_asks_for_everything_once(api_client: Client) -> None:
    query = parse_qs(urlparse(api_client.get("/api/connections/jira/connect")["Location"]).query)
    assert query["audience"] == ["api.atlassian.com"]
    assert query["scope"] == ["read:jira-work read:jira-user write:jira-work offline_access"]
    assert query["prompt"] == ["consent"]
    assert query["redirect_uri"] == [f"{browser_origin()}/api/connections/jira/callback"]


def test_one_click_reports_the_configured_apps(api_client: Client) -> None:
    assert api_client.get("/api/connections").json()["one_click"] == {
        "jira": True,
        "notion": True,
        "gmail": True,
    }


@override_settings(ATLASSIAN_OAUTH_CLIENT_ID="")
def test_without_an_app_connect_says_to_paste_a_token(api_client: Client) -> None:
    response = api_client.get("/api/connections/jira/connect")
    assert response.status_code == 404
    assert "paste an API token" in response.json()["error"]


def test_a_callback_with_another_tabs_state_is_refused(api_client: Client) -> None:
    start(api_client, "jira")
    response = api_client.get("/api/connections/jira/callback?state=forged&code=c")
    assert banner(response) == "error=connect_expired&source=jira"


# -------------------------------------------------------------- callbacks --


@respx.mock
def test_jira_connect_stores_the_site_and_refresh_token_in_gos_shape(
    api_client: Client, user: User
) -> None:
    state = start(api_client, "jira")
    exchange = respx.post(oauthapps.ATLASSIAN_TOKEN_URL).respond(
        json={"access_token": "at", "refresh_token": "rt", "expires_in": 3600}
    )
    respx.get(f"{oauthapps.ATLASSIAN_API_URL}/oauth/token/accessible-resources").respond(
        json=[
            {"id": "conf", "url": "https://c.example", "scopes": ["read:confluence"]},
            {"id": CLOUD, "url": SITE, "name": "Acme", "scopes": ["read:jira-work"]},
        ]
    )
    myself = respx.get(f"{GATEWAY}/rest/api/3/myself").respond(json={"accountId": "a"})

    response = api_client.get(f"/api/connections/jira/callback?state={state}&code=c")

    assert banner(response) == "connected=jira"
    assert json.loads(exchange.calls[0].request.content)["client_secret"] == "asecret"
    assert myself.calls[0].request.headers["Authorization"] == "Bearer at"
    row = UserConnection.objects.get(user=user, source="jira")
    assert row.identity == {"site_url": SITE}
    plaintext = json.loads(build_cipher().decrypt(bytes(row.credentials_ciphertext)))
    assert plaintext | {"email": "", "api_token": ""} == {
        "base_url": SITE,
        "email": "",
        "api_token": "",
        "cloud_id": CLOUD,
        "refresh_token": "rt",
    }


@respx.mock
def test_a_consent_with_no_jira_site_says_so(api_client: Client) -> None:
    state = start(api_client, "jira")
    respx.post(oauthapps.ATLASSIAN_TOKEN_URL).respond(
        json={"access_token": "at", "refresh_token": "rt"}
    )
    respx.get(f"{oauthapps.ATLASSIAN_API_URL}/oauth/token/accessible-resources").respond(json=[])
    response = api_client.get(f"/api/connections/jira/callback?state={state}&code=c")
    assert banner(response) == "error=jira_no_site&source=jira"


@respx.mock
def test_notion_connect_validates_and_stores_the_token(api_client: Client, user: User) -> None:
    state = start(api_client, "notion")
    exchange = respx.post(oauthapps.NOTION_TOKEN_URL).respond(
        json={"access_token": "nt", "workspace_name": "Acme WS"}
    )
    respx.get("https://api.notion.com/v1/users/me").respond(
        json={"object": "user", "type": "bot", "name": "Crossread", "bot": {}}
    )

    response = api_client.get(f"/api/connections/notion/callback?state={state}&code=c")

    assert banner(response) == "connected=notion"
    assert exchange.calls[0].request.headers["Authorization"].startswith("Basic ")
    row = UserConnection.objects.get(user=user, source="notion")
    assert row.identity == {"bot_name": "Crossread", "workspace_name": "Acme WS"}


def test_a_declined_consent_bounces_with_the_providers_word(api_client: Client) -> None:
    state = start(api_client, "notion")
    response = api_client.get(f"/api/connections/notion/callback?state={state}&error=access_denied")
    assert banner(response) == "error=access_denied&source=notion"


# ------------------------------------------------------------------ runs --


def oauth_jira(user: User, refresh: str = "rt") -> None:
    service().save(
        user.id,
        "jira",
        JiraCredentials(base_url=SITE, cloud_id=CLOUD, refresh_token=refresh),
        {"site_url": SITE},
    )


@respx.mock
def test_a_run_uses_the_gateway_and_saves_the_rotated_refresh_token(user: User) -> None:
    oauth_jira(user)
    respx.post(oauthapps.ATLASSIAN_TOKEN_URL).respond(
        json={"access_token": "fresh", "refresh_token": "rt2", "expires_in": 3600}
    )
    registry, sources = RegistryBuilder(service(), None).for_user(user.id)

    assert sources.connected == ("jira",)
    assert service().load(user.id, "jira", JiraCredentials).refresh_token == "rt2"
    search = respx.get(f"{GATEWAY}/rest/api/3/search/jql").respond(
        json={"issues": [{"key": "ACME-1", "fields": {"summary": "s"}}]}
    )
    result = registry.get("jira_search_issues").execute('{"jql": "project = ACME"}')  # type: ignore[union-attr]
    assert search.calls[0].request.headers["Authorization"] == "Bearer fresh"
    # Browse links point at the site, not the gateway.
    assert result.evidence[0].url == f"{SITE}/browse/ACME-1"


@respx.mock
def test_a_revoked_grant_marks_the_connection_for_reconnecting(user: User) -> None:
    oauth_jira(user)
    respx.post(oauthapps.ATLASSIAN_TOKEN_URL).respond(400, json={"error": "invalid_grant"})
    with pytest.raises(NoUsableSources):
        RegistryBuilder(service(), None).for_user(user.id)
    row = UserConnection.objects.get(user=user, source="jira")
    assert row.status == "error"
    assert row.last_error.startswith("Jira access was revoked or expired — reconnect Jira")


def test_a_rotation_loses_to_a_reconnect_that_happened_meanwhile(user: User) -> None:
    oauth_jira(user, refresh="newer")
    assert not service().rotate_jira_refresh_token(user.id, "older", "rt2")
    assert service().load(user.id, "jira", JiraCredentials).refresh_token == "newer"


def test_a_pasted_token_connection_still_uses_basic_auth(user: User) -> None:
    from cortex.connections.registry import jira_client

    client, tokens = jira_client(
        UUID(int=1), JiraCredentials(base_url=SITE, email="a@b.c", api_token="t")
    )
    assert tokens is None and client.browse_url("X-1") == f"{SITE}/browse/X-1"
