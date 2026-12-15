"""One-click connect for Jira and Notion: GET /api/connections/{jira,notion}/{connect,callback}."""

from __future__ import annotations

import hmac
import logging
from collections.abc import Callable
from urllib.parse import quote, urlencode

from django.conf import settings
from django.http import HttpRequest, HttpResponse, HttpResponseRedirect

from cortex import auth as oauth
from cortex.api.auth import current_user
from cortex.api.errors import NotFound
from cortex.api.router import api
from cortex.connections import oauthapps
from cortex.connections.service import (
    SOURCE_JIRA,
    SOURCE_NOTION,
    JiraCredentials,
    NotionCredentials,
    build_connection_service,
)
from cortex.tools.jira import JiraClient
from cortex.tools.notion import NotionClient

logger = logging.getLogger(__name__)


def _cookie(source: str) -> str:
    """Per source, so parallel flows in two tabs don't clobber each other."""
    return f"{oauth.CONNECT_STATE_COOKIE_NAME}_{source}"


def _redirect_uri(source: str) -> str:
    return f"{oauth.browser_origin()}/api/connections/{source}/callback"


def _connections(query: str) -> HttpResponseRedirect:
    return HttpResponseRedirect(f"{settings.FRONTEND_ORIGIN}/connections?{query}")


def _start(request: HttpRequest, source: str, consent_url: Callable[[str], str]) -> HttpResponse:
    state = oauth.random_state()
    response = HttpResponseRedirect(consent_url(state))
    oauth.set_auth_cookie(
        response,
        request,
        _cookie(source),
        state,
        oauth.CONNECT_STATE_COOKIE_PATH,
        max_age=int(oauth.STATE_TTL.total_seconds()),
    )
    return response


def _finish(request: HttpRequest, source: str) -> tuple[str, HttpResponse | None]:
    """The callback's code, or the banner redirect to send instead."""
    expected = request.COOKIES.get(_cookie(source), "")
    if not expected or not hmac.compare_digest(expected, request.GET.get("state", "")):
        return "", _connections(f"error=connect_expired&source={source}")
    if declined := request.GET.get("error", ""):
        return "", _connections(f"error={quote(declined, safe='')}&source={source}")
    code = request.GET.get("code", "")
    if not code:
        return "", _connections(f"error=connect_failed&source={source}")
    return code, None


def _cleared(request: HttpRequest, source: str, response: HttpResponse) -> HttpResponse:
    oauth.clear_auth_cookie(response, request, _cookie(source), oauth.CONNECT_STATE_COOKIE_PATH)
    return response


@api.get("/connections/notion/connect", url_name="notion_connect")
def notion_connect(request: HttpRequest) -> HttpResponse:
    """The user picks pages on Notion's consent screen."""
    if not oauthapps.notion_configured():
        raise NotFound("this server has no Notion app — paste an integration token instead")
    query = {
        "client_id": str(settings.NOTION_OAUTH_CLIENT_ID),
        "redirect_uri": _redirect_uri(SOURCE_NOTION),
        "response_type": "code",
        "owner": "user",
    }
    return _start(
        request,
        SOURCE_NOTION,
        lambda state: f"{oauthapps.NOTION_AUTH_URL}?{urlencode({**query, 'state': state})}",
    )


@api.get("/connections/notion/callback", url_name="notion_callback")
def notion_callback(request: HttpRequest) -> HttpResponse:
    """Exchange, one live call to prove the token works, encrypted store."""
    user = current_user(request)
    if not oauthapps.notion_configured():
        raise NotFound("not found")
    code, bounce = _finish(request, SOURCE_NOTION)
    if bounce is not None:
        return _cleared(request, SOURCE_NOTION, bounce)
    try:
        grant = oauthapps.notion_exchange(code, _redirect_uri(SOURCE_NOTION))
        bot = NotionClient(token=grant.access_token).current_bot()
    except Exception:
        logger.exception("connections: notion connect failed")
        return _cleared(request, SOURCE_NOTION, _connections("error=connect_failed&source=notion"))
    build_connection_service().save(
        user.id,
        SOURCE_NOTION,
        NotionCredentials(token=grant.access_token, refresh_token=grant.refresh_token),
        {"bot_name": bot.name, "workspace_name": bot.workspace_name or grant.workspace_name},
    )
    return _cleared(request, SOURCE_NOTION, _connections("connected=notion"))


@api.get("/connections/jira/connect", url_name="jira_connect")
def jira_connect(request: HttpRequest) -> HttpResponse:
    """The user picks the site on Atlassian's consent screen."""
    if not oauthapps.atlassian_configured():
        raise NotFound("this server has no Atlassian app — paste an API token instead")
    query = {
        "audience": "api.atlassian.com",
        "client_id": str(settings.ATLASSIAN_OAUTH_CLIENT_ID),
        "scope": " ".join(oauthapps.ATLASSIAN_SCOPES),
        "redirect_uri": _redirect_uri(SOURCE_JIRA),
        "response_type": "code",
        "prompt": "consent",
    }
    return _start(
        request,
        SOURCE_JIRA,
        lambda state: f"{oauthapps.ATLASSIAN_AUTH_URL}?{urlencode({**query, 'state': state})}",
    )


@api.get("/connections/jira/callback", url_name="jira_callback")
def jira_callback(request: HttpRequest) -> HttpResponse:
    """Exchange, find the granted site, one live call as the user, encrypted store."""
    user = current_user(request)
    if not oauthapps.atlassian_configured():
        raise NotFound("not found")
    code, bounce = _finish(request, SOURCE_JIRA)
    if bounce is not None:
        return _cleared(request, SOURCE_JIRA, bounce)
    try:
        token = oauthapps.atlassian_exchange(code, _redirect_uri(SOURCE_JIRA))
        site = oauthapps.jira_site(token.access_token)
        JiraClient(
            base_url=oauthapps.jira_api_base(site.cloud_id),
            site_url=site.url,
            access_token=lambda: token.access_token,
        ).myself()
    except oauthapps.NoJiraSiteError:
        return _cleared(request, SOURCE_JIRA, _connections("error=jira_no_site&source=jira"))
    except Exception:
        logger.exception("connections: jira connect failed")
        return _cleared(request, SOURCE_JIRA, _connections("error=connect_failed&source=jira"))
    # Only the site is stored: the Atlassian app is declared as storing no
    # personal data, so no name or email.
    build_connection_service().save(
        user.id,
        SOURCE_JIRA,
        JiraCredentials(
            base_url=site.url, cloud_id=site.cloud_id, refresh_token=token.refresh_token
        ),
        {"site_url": site.url},
    )
    return _cleared(request, SOURCE_JIRA, _connections("connected=jira"))
