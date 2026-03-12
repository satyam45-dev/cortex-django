"""The loop driving the real Jira tools, with only the network faked.

Everything else in the suite exercises the loop against stub tools or the tools
against a mock transport. This joins the two, so a mismatch between the tool
contract and what the loop does with it is caught here rather than by the first
paid run.
"""

from __future__ import annotations

from typing import Any

import httpx
import pytest

from cortex.agent.events import TOOL_CALL_STARTED
from cortex.llm import FakeProvider, ProviderStep
from cortex.models import ToolCall as ToolCallRow
from cortex.models import User
from cortex.tools.jira.client import JiraClient
from cortex.tools.jira.tools import new_tools
from tests.test_agent_loop import a_run, calls, drive, observations, payloads
from tests.test_jira_tools import BASE, Site, adf

pytestmark = pytest.mark.django_db

ATLAS_12 = {
    "key": "ATLAS-12",
    "fields": {
        "summary": "Integrate refunds API with the payment provider sandbox",
        "status": {"name": "Blocked"},
        "assignee": {"displayName": "Priya Raman"},
        "duedate": "2026-08-07",
        "updated": "2026-06-09T11:00:00.000+0000",
        "description": adf("BLOCKED: the provider has not delivered the v3 refunds sandbox."),
    },
}

SITE_ROUTES: dict[str, Any] = {
    "/rest/api/3/search/jql": {"issues": [ATLAS_12], "isLast": True},
    "/rest/api/3/issue/ATLAS-12": ATLAS_12,
    "/rest/api/3/issue/ATLAS-12/comment": {
        "comments": [
            {
                "id": "10001",
                "author": {"displayName": "Priya Raman"},
                "created": "2026-06-09T11:00:00.000+0000",
                "body": adf("Still waiting on the provider's sandbox."),
            }
        ]
    },
}


def jira_tools(site: Site) -> list[Any]:
    client = JiraClient(
        base_url=BASE,
        email="bot@acme.test",
        api_token="secret-token",
        min_interval=-1,
        http_client=httpx.Client(transport=httpx.MockTransport(site)),
    )
    return new_tools(client)


def test_a_two_hop_investigation_runs_end_to_end(user: User) -> None:
    site = Site(SITE_ROUTES)
    run = a_run(user, "which Atlas issues are blocked, and why?")
    provider = FakeProvider(
        ProviderStep(
            kind="tools",
            tool_calls=calls(
                (
                    "c1",
                    "jira_search_issues",
                    '{"jql": "project = ATLAS AND status = Blocked"}',
                )
            ),
        ),
        ProviderStep(
            kind="tools",
            tool_calls=calls(("c2", "jira_get_comments", '{"key": "ATLAS-12"}')),
        ),
        ProviderStep(kind="tools", text="ATLAS-12 is blocked on the provider's sandbox."),
        ProviderStep(kind="tools", text="ATLAS-12 is blocked on the provider's sandbox."),
    )

    drive(run, provider, *jira_tools(site))

    run.refresh_from_db()
    assert run.status == "completed"
    assert run.answer == "ATLAS-12 is blocked on the provider's sandbox."

    tools_used = [p["tool"] for p in payloads(run, TOOL_CALL_STARTED)]
    assert tools_used == ["jira_search_issues", "jira_get_comments"]
    # The legacy search endpoint is 410 Gone; it must never be reached.
    assert "/rest/api/3/search" not in site.paths


def test_the_observations_are_fenced_and_carry_the_rendered_content(user: User) -> None:
    site = Site(SITE_ROUTES)
    run = a_run(user)
    provider = FakeProvider(
        ProviderStep(
            kind="tools",
            tool_calls=calls(("c1", "jira_get_issue", '{"key": "ATLAS-12"}')),
        ),
        ProviderStep(kind="tools", text="done"),
        ProviderStep(kind="tools", text="done"),
    )

    drive(run, provider, *jira_tools(site))

    observation = observations(run)[0]
    assert observation.startswith('<tool_result tool="jira_get_issue" trust="untrusted">')
    assert "ATLAS-12" in observation
    assert "the provider has not delivered the v3 refunds sandbox" in observation


def test_evidence_reaches_the_tool_call_row(user: User) -> None:
    """A tool that returns content without evidence produces claims that can
    never be sourced, so the count is asserted on the row the trace reads."""
    site = Site(SITE_ROUTES)
    run = a_run(user)
    provider = FakeProvider(
        ProviderStep(
            kind="tools",
            tool_calls=calls(("c1", "jira_get_comments", '{"key": "ATLAS-12"}')),
        ),
        ProviderStep(kind="tools", text="done"),
        ProviderStep(kind="tools", text="done"),
    )

    drive(run, provider, *jira_tools(site))

    row = ToolCallRow.objects.get(agent_run=run)
    assert row.tool_name == "jira_get_comments"
    assert row.arguments == {"key": "ATLAS-12"}
    assert row.status == "ok"
    assert row.evidence_count == 1
    assert row.result_summary and "ATLAS-12" in row.result_summary


def test_a_rejected_query_comes_back_as_a_correctable_observation(user: User) -> None:
    """Jira's own message explains the mistake precisely enough for the model to
    fix the query, and it carries no URL — so it is passed through verbatim."""
    attempts: list[httpx.Request] = []

    def reject(request: httpx.Request) -> httpx.Response:
        attempts.append(request)
        return httpx.Response(
            400, json={"errorMessages": ["Field 'stats' does not exist or is not searchable."]}
        )

    client = JiraClient(
        base_url=BASE,
        email="bot@acme.test",
        api_token="secret-token",
        min_interval=-1,
        http_client=httpx.Client(transport=httpx.MockTransport(reject)),
    )
    run = a_run(user)
    provider = FakeProvider(
        ProviderStep(
            kind="tools",
            tool_calls=calls(("c1", "jira_search_issues", '{"jql": "stats = Blocked"}')),
        ),
        ProviderStep(kind="tools", text="I could not search that way."),
        ProviderStep(kind="tools", text="I could not search that way."),
    )

    drive(run, provider, *new_tools(client))

    run.refresh_from_db()
    assert run.status == "completed"
    observation = observations(run)[0]
    assert "Field 'stats' does not exist" in observation
    assert BASE not in observation
    # A 400 is permanent, so it is asked once rather than retried.
    assert len(attempts) == 1
