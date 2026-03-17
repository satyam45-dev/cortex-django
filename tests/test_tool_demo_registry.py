"""The demo registry. Every source is optional, so a site configured with one
of them still runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from cortex.tools import Proposing
from cortex.tools.registry import build_demo_registry

JIRA = {
    "JIRA_BASE_URL": "https://demo.atlassian.net",
    "JIRA_EMAIL": "demo@example.test",
    "JIRA_API_TOKEN": "token",
}
KNOWLEDGE_BASE = "search_knowledge_base"

NO_SOURCES: dict[str, Any] = {
    **dict.fromkeys(JIRA, ""),
    "NOTION_TOKEN": "",
    "GMAIL_CREDENTIALS_JSON": "",
    "GMAIL_TOKEN_PATH": "",
    "GMAIL_QUERY_SCOPE": "",
}


@pytest.fixture
def no_sources(settings: Any) -> Any:
    """The suite must never build a client against the live demo credentials
    that are sitting in the environment."""
    for name, value in NO_SOURCES.items():
        setattr(settings, name, value)
    return settings


def gmail_files(tmp_path: Path) -> dict[str, str]:
    credentials = tmp_path / "credentials.json"
    credentials.write_text(
        json.dumps(
            {
                "installed": {
                    "client_id": "id.apps.googleusercontent.com",
                    "client_secret": "secret",
                    "auth_uri": "https://accounts.google.com/o/oauth2/auth",
                    "token_uri": "https://oauth2.googleapis.com/token",
                }
            }
        )
    )
    token = tmp_path / "token.json"
    token.write_text(json.dumps({"access_token": "a", "refresh_token": "r", "expiry": 0}))
    return {"GMAIL_CREDENTIALS_JSON": str(credentials), "GMAIL_TOKEN_PATH": str(token)}


def test_no_configured_sources_builds_an_empty_registry(no_sources: Any) -> None:
    assert build_demo_registry().names() == []


def test_jira_alone_registers_its_five_read_tools(no_sources: Any) -> None:
    for name, value in JIRA.items():
        setattr(no_sources, name, value)

    assert build_demo_registry().names() == [
        "jira_get_comments",
        "jira_get_issue",
        "jira_get_issue_history",
        "jira_list_projects",
        "jira_search_issues",
        KNOWLEDGE_BASE,
    ]


def test_notion_alone_registers_its_two_read_tools(no_sources: Any) -> None:
    no_sources.NOTION_TOKEN = "secret_token"
    assert build_demo_registry().names() == [
        "notion_get_page",
        "notion_search",
        KNOWLEDGE_BASE,
    ]


def test_gmail_alone_registers_its_two_read_tools(no_sources: Any, tmp_path: Path) -> None:
    for name, value in gmail_files(tmp_path).items():
        setattr(no_sources, name, value)
    no_sources.GMAIL_QUERY_SCOPE = "label:cortex-demo"

    assert build_demo_registry().names() == [
        "gmail_get_message",
        "gmail_search",
        KNOWLEDGE_BASE,
    ]


def test_the_knowledge_base_is_registered_only_where_the_demo_corpus_is(
    no_sources: Any,
) -> None:
    """The indexed corpus IS the demo workspace: offering it to a user answering
    from their own Jira would let demo content into an answer about real data."""
    assert KNOWLEDGE_BASE not in build_demo_registry().names()

    no_sources.NOTION_TOKEN = "secret_token"
    assert KNOWLEDGE_BASE in build_demo_registry().names()


def test_the_gmail_client_is_never_built_unscoped(no_sources: Any, tmp_path: Path) -> None:
    """The demo mailbox is a real person's, so an unscoped client here would
    hand the agent the whole thing."""
    for name, value in gmail_files(tmp_path).items():
        setattr(no_sources, name, value)
    no_sources.GMAIL_QUERY_SCOPE = ""

    with pytest.raises(ValueError, match="query_scope is required"):
        build_demo_registry()


def test_every_source_together_registers_ten_tools(no_sources: Any, tmp_path: Path) -> None:
    for name, value in {**JIRA, **gmail_files(tmp_path)}.items():
        setattr(no_sources, name, value)
    no_sources.NOTION_TOKEN = "secret_token"
    no_sources.GMAIL_QUERY_SCOPE = "label:cortex-demo"

    registry = build_demo_registry()
    assert len(registry) == 10
    assert registry.names() == sorted(registry.names())


def test_the_demo_registry_holds_read_tools_only(no_sources: Any, tmp_path: Path) -> None:
    """The loop is handed a registry and never a writer, which is what makes
    "the loop performs no side effect" structural rather than a convention."""
    for name, value in {**JIRA, **gmail_files(tmp_path)}.items():
        setattr(no_sources, name, value)
    no_sources.NOTION_TOKEN = "secret_token"
    no_sources.GMAIL_QUERY_SCOPE = "label:cortex-demo"

    registry = build_demo_registry()
    assert registry.write_names() == []
    assert not any(isinstance(registry.get(name), Proposing) for name in registry.names())
