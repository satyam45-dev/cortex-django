"""The content-type guard, as one table over every mutating endpoint.

It is CSRF defence rather than validation, and it is the half of the defence
that is a per-endpoint call rather than middleware — so a new mutating endpoint
that forgets it fails here. Without it a POST is a CORS-"simple" request that
any page the user happens to be visiting could send cross-origin with no
preflight at all.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from django.test import Client

pytestmark = pytest.mark.django_db

FORM = "application/x-www-form-urlencoded"

# Every endpoint that changes something. The bodies are deliberately valid: what
# is being asserted is that the guard fires before anything else looks at them.
MUTATING = [
    ("post", "/api/chat", {"message": "hello"}),
    ("put", "/api/settings/llm-key", {"provider": "openai", "key": "sk-x"}),
    ("put", "/api/connections/jira", {"base_url": "https://x.atlassian.net"}),
    ("put", "/api/connections/notion", {"token": "ntn_x"}),
    ("put", "/api/connections/mode", {"use_demo_workspace": True}),
    ("post", "/api/documents/refresh", {}),
    ("post", "/api/admin/index", {}),
]


@pytest.fixture(autouse=True)
def admitted_everywhere(settings: Any) -> None:
    """The caller is an admin and the deployment indexes all three sources, so
    every row of the table reaches its own guard rather than a gate in front of
    it — the admin check and the "no indexing configured" branch both run first.
    """
    settings.DEMO_JIRA = True
    settings.DEMO_NOTION = True
    settings.DEMO_GMAIL = True
    settings.ADMIN_EMAILS = [str(settings.DEV_USER_EMAIL).lower()]


@pytest.mark.parametrize(("method", "path", "body"), MUTATING)
def test_every_mutating_endpoint_demands_json(
    api_client: Client, method: str, path: str, body: dict[str, Any]
) -> None:
    send = getattr(api_client, method)

    response = send(path, data=json.dumps(body), content_type=FORM)

    assert response.status_code == 415, path
    assert response.json() == {"error": "content-type must be application/json"}


@pytest.mark.parametrize(("method", "path", "body"), MUTATING)
def test_the_guard_runs_before_the_caller_is_told_anything_else(
    api_client: Client, method: str, path: str, body: dict[str, Any]
) -> None:
    """With no body at all, which is the shape a CSRF payload sends."""
    send = getattr(api_client, method)

    response = send(path, data="", content_type=FORM, CONTENT_TYPE=FORM)

    assert response.status_code == 415, path
