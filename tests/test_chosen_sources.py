"""A question can be limited to some sources (`POST /api/chat` `sources`)."""

from __future__ import annotations

import json
from uuid import UUID

import pytest
from django.test import Client

from cortex.agent import run_agent
from cortex.agent.chosen import NO_CHOSEN_SOURCES_REASON, restrict_sources
from cortex.agent.prompt import Sources
from cortex.llm import FakeProvider, ProviderStep
from cortex.models import AgentRun, Conversation, Message, User, UserLLMKey
from cortex.tools import Registry
from tests.stubtools import StubTool

pytestmark = pytest.mark.django_db

ALL = Registry(
    StubTool("jira_search_issues"),
    StubTool("notion_search"),
    StubTool("gmail_search"),
    StubTool("search_knowledge_base"),
)
USER_MODE = Sources(mode="user", connected=("gmail", "jira", "notion"))


# ------------------------------------------------------------ restriction --


def test_no_choice_leaves_the_run_untouched() -> None:
    registry, sources, usable = restrict_sources(ALL, USER_MODE, None)
    assert registry is ALL and sources is USER_MODE and usable


def test_a_choice_covering_everything_leaves_the_prompt_unchanged() -> None:
    registry, sources, usable = restrict_sources(ALL, USER_MODE, ["gmail", "jira", "notion"])
    assert registry is ALL and sources is USER_MODE and usable


def test_a_subset_drops_other_sources_and_the_knowledge_base() -> None:
    registry, sources, usable = restrict_sources(ALL, USER_MODE, ["jira"])
    assert registry.names() == ["jira_search_issues"]
    assert sources == Sources(mode="user", connected=("jira",), chosen=True)
    assert usable


def test_a_choice_the_workspace_lacks_is_unusable() -> None:
    jira_only = Registry(StubTool("jira_search_issues"), StubTool("search_knowledge_base"))
    registry, _, usable = restrict_sources(jira_only, USER_MODE, ["gmail"])
    assert registry.names() == []
    assert not usable


# --------------------------------------------------------------- the run --


def question(owner: User, sources: list[str] | None) -> AgentRun:
    conversation = Conversation.objects.create(user=owner, title="q")
    Message.objects.create(conversation=conversation, role="user", content="q")
    return AgentRun.objects.create(
        conversation=conversation, query="q", status="pending", sources=sources
    )


def everything(_: UUID) -> tuple[Registry, Sources]:
    return ALL, USER_MODE


def test_a_limited_run_sees_only_the_chosen_tools_and_says_so(user: User) -> None:
    run = question(user, ["jira"])
    run_agent(
        run.id,
        FakeProvider(ProviderStep(kind="plain", text="a"), ProviderStep(kind="plain", text="a")),
        registry_for_user=everything,
    )

    started = run.events.get(type="run_started").payload
    assert started["tools"] == ["jira_search_issues"]
    assert started["sources"] == {"mode": "user", "connected": ["jira"], "chosen": True}
    assert "the system the user chose for this question" in started["system_prompt"]


def test_an_unlimited_run_omits_chosen(user: User) -> None:
    run = question(user, None)
    run_agent(
        run.id,
        FakeProvider(ProviderStep(kind="plain", text="a"), ProviderStep(kind="plain", text="a")),
        registry_for_user=everything,
    )
    assert "chosen" not in run.events.get(type="run_started").payload["sources"]


def test_a_choice_nothing_satisfies_fails_the_run_with_its_own_remedy(user: User) -> None:
    run = question(user, ["gmail"])

    def jira_only(_: UUID) -> tuple[Registry, Sources]:
        return Registry(StubTool("jira_search_issues")), Sources(mode="user", connected=("jira",))

    run_agent(run.id, FakeProvider(), registry_for_user=jira_only)

    run.refresh_from_db()
    assert run.status == "failed"
    assert run.error == NO_CHOSEN_SOURCES_REASON


# ------------------------------------------------------------- the API --


@pytest.fixture
def ready(api_client: Client, user: User, monkeypatch: pytest.MonkeyPatch) -> Client:
    UserLLMKey.objects.create(user=user, provider="openai", key_ciphertext=b"x", key_last4="1234")
    monkeypatch.setattr(
        "cortex.api.chat.build_connection_service",
        lambda: type("S", (), {"has_sources": lambda self, _: True})(),
    )
    monkeypatch.setattr(
        "cortex.api.chat.get_enqueuer",
        lambda: type("E", (), {"enqueue_agent_run": lambda self, _: None})(),
    )
    return api_client


def post(client: Client, body: dict[str, object]) -> tuple[int, dict[str, object]]:
    response = client.post("/api/chat", json.dumps(body), content_type="application/json")
    return response.status_code, response.json()


def test_chosen_sources_are_stored_sorted_and_deduped(ready: Client) -> None:
    status, body = post(ready, {"message": "hi", "sources": [" Notion", "jira", "notion"]})
    assert status == 202
    assert AgentRun.objects.get(id=body["run_id"]).sources == ["jira", "notion"]


def test_no_sources_field_means_every_source(ready: Client) -> None:
    status, body = post(ready, {"message": "hi"})
    assert status == 202
    assert AgentRun.objects.get(id=body["run_id"]).sources is None


@pytest.mark.parametrize(
    ("sources", "error"),
    [
        (["slack"], 'unknown source "slack": use jira, notion or gmail'),
        ([], "sources must name at least one of jira, notion or gmail"),
        ("jira", "invalid JSON body"),
        ([1], "invalid JSON body"),
    ],
)
def test_bad_sources_are_refused_with_the_go_messages(
    ready: Client, sources: object, error: str
) -> None:
    assert post(ready, {"message": "hi", "sources": sources}) == (400, {"error": error})
