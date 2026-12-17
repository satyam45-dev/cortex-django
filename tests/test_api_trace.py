"""`assemble_trace` and GET /api/runs/{id}/trace."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

import pytest
from django.test import Client
from django.utils import timezone

from cortex.agent.events import (
    ANSWER,
    CONTEXT_COMPACTION,
    LLM_CALL,
    RUN_FAILED,
    RUN_FINISHED,
    TOOL_CALL_STARTED,
)
from cortex.agent.trace import assemble_trace, trace_totals
from cortex.models import AgentRun, Citation, Conversation, Evidence, RunEvent, ToolCall, User

pytestmark = pytest.mark.django_db


def make_run(owner: User, **fields: Any) -> AgentRun:
    conversation = Conversation.objects.create(user=owner, title="t")
    defaults: dict[str, Any] = {"query": "why is ATLAS-1 blocked?", "status": "running"}
    defaults.update(fields)
    return AgentRun.objects.create(conversation=conversation, **defaults)


def an_event(seq: int, event_type: str, payload: dict[str, Any]) -> RunEvent:
    """Unsaved: the assembly is pure, so a hand-built list is a legitimate input."""
    return RunEvent(seq=seq, type=event_type, payload=payload, created_at=None)


# -------------------------------------------------------- the pure assembly --


def test_totals_are_counted_from_the_events_while_a_run_is_still_in_flight(user: User) -> None:
    """The live-trace case: no terminal event exists yet, and reporting zeros
    would make the panel look broken rather than busy."""
    run = make_run(user)
    events = [
        an_event(1, LLM_CALL, {"iteration": 1, "input_tokens": 100, "output_tokens": 10}),
        an_event(2, TOOL_CALL_STARTED, {"tool": "jira_search_issues"}),
        an_event(3, LLM_CALL, {"iteration": 2, "input_tokens": 250, "output_tokens": 30}),
    ]

    assert trace_totals(run, events) == {
        "iterations": 2,
        "tool_calls": 1,
        "llm_calls": 2,
        "input_tokens": 350,
        "output_tokens": 40,
        "latency_ms": 0,
    }


def test_the_terminal_event_overrides_the_counted_iterations(user: User) -> None:
    run = make_run(user)
    events = [
        an_event(1, LLM_CALL, {"iteration": 1, "input_tokens": 100, "output_tokens": 10}),
        an_event(2, RUN_FINISHED, {"iterations": 4, "latency_ms": 41233}),
    ]

    totals = trace_totals(run, events)

    assert totals["iterations"] == 4
    assert totals["latency_ms"] == 41233


def test_the_stored_row_overrides_the_terminal_event(user: User) -> None:
    """The stored totals are what the run was billed for, and a summarization
    call outside the transcript contributes to them."""
    run = make_run(user, input_tokens=31402, output_tokens=1880, latency_ms=41999)
    events = [
        an_event(1, LLM_CALL, {"iteration": 1, "input_tokens": 100, "output_tokens": 10}),
        an_event(2, RUN_FINISHED, {"iterations": 4, "latency_ms": 41233}),
    ]

    totals = trace_totals(run, events)

    assert totals["input_tokens"] == 31402
    assert totals["output_tokens"] == 1880
    assert totals["latency_ms"] == 41999


def test_a_failed_run_takes_its_iterations_from_run_failed(user: User) -> None:
    run = make_run(user, status="failed")
    events = [an_event(1, RUN_FAILED, {"iterations": 2, "latency_ms": 900, "error": "nope"})]

    assert trace_totals(run, events)["iterations"] == 2


def test_the_timeline_carries_the_stored_payload_verbatim(user: User) -> None:
    run = make_run(user)
    payload = {"answer": "blocked [1]", "iterations": 4, "forced": False, "nested": {"a": [1, 2]}}
    events = [
        an_event(1, ANSWER, payload),
        # Written to the database but absent from the browser's listener list:
        # it appears in the trace timeline only.
        an_event(2, CONTEXT_COMPACTION, {"iteration": 3, "tokens_before": 90000}),
    ]

    trace = assemble_trace(run, events, [], [], [])

    assert trace["timeline"][0]["payload"] == payload
    assert trace["timeline"][0]["payload"] is payload
    assert [entry["type"] for entry in trace["timeline"]] == [ANSWER, CONTEXT_COMPACTION]
    assert "at" in trace["timeline"][0] and trace["timeline"][0]["at"] is None


# --------------------------------------------------------------- the handler --


def a_full_run(owner: User) -> AgentRun:
    run = make_run(
        owner,
        status="completed",
        model="gpt-4o",
        answer="ATLAS-12 is blocked [1].",
        latency_ms=41233,
        input_tokens=31402,
        output_tokens=1880,
        finished_at=timezone.now(),
    )
    call = ToolCall.objects.create(
        agent_run=run,
        seq=1,
        tool_name="jira_search_issues",
        arguments={"jql": "project = ATLAS"},
        result_summary="4 issues matched",
        evidence_count=1,
        latency_ms=812,
        status="ok",
    )
    item = Evidence.objects.create(
        agent_run=run,
        tool_call=call,
        seq=1,
        source="jira",
        external_id="ATLAS-12",
        title="Integrate refunds API",
        url="https://example.test/browse/ATLAS-12",
        snippet="blocked on procurement",
        source_timestamp=datetime(2026, 6, 14, 9, 30, tzinfo=UTC),
    )
    Citation.objects.create(
        agent_run=run, evidence=item, marker="[1]", claim_text="ATLAS-12 is blocked"
    )
    RunEvent.objects.create(
        agent_run=run, seq=1, type=RUN_FINISHED, payload={"iterations": 4, "latency_ms": 41233}
    )
    return run


def test_the_trace_carries_every_section_for_a_finished_run(user: User, api_client: Client) -> None:
    run = a_full_run(user)

    response = api_client.get(f"/api/runs/{run.id}/trace")

    assert response.status_code == 200
    body = response.json()
    assert body["run_id"] == str(run.id)
    assert body["status"] == "completed"
    assert body["totals"]["input_tokens"] == 31402
    assert body["tool_calls"][0]["tool"] == "jira_search_issues"
    assert body["tool_calls"][0]["arguments"] == {"jql": "project = ATLAS"}
    assert body["evidence"][0]["external_id"] == "ATLAS-12"
    assert body["citations"][0] == {
        "marker": "[1]",
        "claim": "ATLAS-12 is blocked",
        "evidence_id": str(Evidence.objects.get(agent_run=run).id),
        "evidence_seq": 1,
        "source": "jira",
        "external_id": "ATLAS-12",
        "title": "Integrate refunds API",
        "url": "https://example.test/browse/ATLAS-12",
        "snippet": "blocked on procurement",
        "source_timestamp": "2026-06-14T09:30:00Z",
    }


def test_timestamps_are_rfc3339_utc(user: User, api_client: Client) -> None:
    run = a_full_run(user)

    body = api_client.get(f"/api/runs/{run.id}/trace").json()

    for value in (body["created_at"], body["finished_at"], body["timeline"][0]["at"]):
        assert value is not None and value.endswith("Z")


def test_every_nullable_field_is_sent_as_null(user: User, api_client: Client) -> None:
    run = make_run(user, status="pending", model=None)
    call = ToolCall.objects.create(
        agent_run=run, seq=1, tool_name="stub_tool", arguments={}, status="error"
    )
    Evidence.objects.create(agent_run=run, seq=1, source="jira", external_id="ATLAS-1")
    RunEvent.objects.create(agent_run=run, seq=1, type=TOOL_CALL_STARTED, payload={})

    body = api_client.get(f"/api/runs/{run.id}/trace").json()

    for key in ("model", "answer", "error", "finished_at"):
        assert key in body and body[key] is None
    for key in ("result_summary", "latency_ms", "error"):
        assert key in body["tool_calls"][0] and body["tool_calls"][0][key] is None
    for key in ("title", "url", "snippet", "source_timestamp", "tool_call_id"):
        assert key in body["evidence"][0] and body["evidence"][0][key] is None
    assert body["tool_calls"][0]["at"] is not None
    assert call.id is not None


def test_the_body_carries_exactly_the_contract_keys(user: User, api_client: Client) -> None:
    run = a_full_run(user)

    body = api_client.get(f"/api/runs/{run.id}/trace").json()

    assert set(body) == {
        "run_id",
        "conversation_id",
        "query",
        "status",
        "model",
        "answer",
        "error",
        "created_at",
        "finished_at",
        "totals",
        "timeline",
        "tool_calls",
        "evidence",
        "citations",
    }
    assert set(body["totals"]) == {
        "iterations",
        "tool_calls",
        "llm_calls",
        "input_tokens",
        "output_tokens",
        "latency_ms",
    }


def test_another_users_run_is_not_found(other_user: User, api_client: Client) -> None:
    run = a_full_run(other_user)

    response = api_client.get(f"/api/runs/{run.id}/trace")

    assert response.status_code == 404
    assert response.json() == {"error": "run not found"}


def test_an_unknown_run_is_not_found(user: User, api_client: Client) -> None:
    response = api_client.get(f"/api/runs/{uuid.uuid4()}/trace")

    assert response.status_code == 404
    assert response.json() == {"error": "run not found"}


def test_a_bad_uuid_is_a_bad_request(user: User, api_client: Client) -> None:
    response = api_client.get("/api/runs/not-a-uuid/trace")

    assert response.status_code == 400
    assert response.json() == {"error": "run id must be a UUID"}


# ---------------------------------------------------- end to end, no network --


def test_every_marker_in_the_answer_resolves_to_a_trace_citation(
    user: User, api_client: Client
) -> None:
    """The cross-check the acceptance test runs with curl and jq: the markers in
    the stored answer and the markers in the trace must be the same set."""
    import re

    from cortex.agent.orchestrator import Orchestrator
    from cortex.llm import FakeProvider, ProviderStep
    from cortex.llm import ToolCall as LLMToolCall
    from cortex.tools import Registry, ToolResult
    from tests.stubtools import StubTool, evidence

    conversation = Conversation.objects.create(user=user, title="q")
    run = AgentRun.objects.create(
        conversation=conversation, query="which issues are blocked?", status="pending"
    )
    tool = StubTool(
        behaviour=lambda args: ToolResult(
            content="two blocked issues",
            evidence=(evidence("ATLAS-12"), evidence("ATLAS-31")),
        )
    )
    provider = FakeProvider(
        ProviderStep(
            kind="tools",
            tool_calls=(LLMToolCall(id="c1", name="stub_tool", arguments='{"q":"blocked"}'),),
        ),
        ProviderStep(kind="tools", text="ATLAS-12 and ATLAS-31 are blocked."),
        ProviderStep(kind="tools", text="ATLAS-12 and ATLAS-31 are blocked."),
        ProviderStep(
            kind="structured",
            # The model picks its own numbers and cites one item it was never
            # shown; the validator drops that one and renumbers the rest.
            text=(
                '{"answer_markdown":"ATLAS-12 [7] and ATLAS-31 [3] are blocked, unlike [9].",'
                '"citations":[{"marker":"[7]","evidence_id":1,"claim":"ATLAS-12 is blocked"},'
                '{"marker":"[3]","evidence_id":2,"claim":"ATLAS-31 is blocked"},'
                '{"marker":"[9]","evidence_id":6,"claim":"invented"}]}'
            ),
        ),
    )

    Orchestrator(provider=provider, registry=Registry(tool), model="gpt-4o").run(run.id)

    run.refresh_from_db()
    assert run.status == "completed"
    assert run.answer == "ATLAS-12 [1] and ATLAS-31 [2] are blocked, unlike."

    body = api_client.get(f"/api/runs/{run.id}/trace").json()
    in_answer = sorted(set(re.findall(r"\[\d+\]", run.answer or "")))
    in_trace = sorted({citation["marker"] for citation in body["citations"]})

    assert in_answer == in_trace == ["[1]", "[2]"]
    assert [citation["external_id"] for citation in body["citations"]] == ["ATLAS-12", "ATLAS-31"]
    assert body["citations"][0]["url"] == "https://example.test/browse/ATLAS-12"


def test_citations_come_in_marker_number_order_not_insertion_order(
    user: User, api_client: Client
) -> None:
    """A run's citations are inserted in one transaction and share created_at,
    so the order is the marker's number, as the Go backend sorts: [2] before [10]."""
    run = a_full_run(user)
    item = Evidence.objects.get(agent_run=run)
    for marker in ("[10]", "[2]", "odd"):
        Citation.objects.create(agent_run=run, evidence=item, marker=marker, claim_text="c")
    Citation.objects.filter(agent_run=run).update(created_at=timezone.now())

    body = api_client.get(f"/api/runs/{run.id}/trace").json()
    assert [c["marker"] for c in body["citations"]] == ["[1]", "[2]", "[10]", "odd"]


@pytest.mark.parametrize(
    ("micro", "expected"),
    [
        (972880, "12:00:00.97288Z"),
        (500000, "12:00:00.5Z"),
        (0, "12:00:00Z"),
        (123456, "12:00:00.123456Z"),
    ],
)
def test_timestamps_trim_trailing_zeros_like_go(micro: int, expected: str) -> None:
    from cortex.agent.trace import rfc3339

    assert rfc3339(datetime(2026, 1, 2, 12, 0, 0, micro, tzinfo=UTC)) == "2026-01-02T" + expected
