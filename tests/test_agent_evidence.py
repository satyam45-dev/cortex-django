"""Evidence rows and the `tool_calls` projection.

The properties under test are the two the citation pass depends on: a run's
evidence is numbered 1..N in discovery order, and the same document surfaced
twice keeps the number it already has.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any

import pytest

from cortex.agent.evidence import evidence_key, insert_evidence
from cortex.agent.orchestrator import Orchestrator
from cortex.llm import FakeProvider, ProviderStep, ToolCall
from cortex.models import AgentRun, Conversation, Evidence, Message, User
from cortex.models import ToolCall as ToolCallRow
from cortex.tools import EvidenceItem, Registry, ToolResult
from tests.stubtools import StubTool, evidence

pytestmark = pytest.mark.django_db


def a_run(user: User, question: str = "why is ATLAS-1 blocked?") -> AgentRun:
    conversation = Conversation.objects.create(user=user, title=question)
    Message.objects.create(conversation=conversation, role="user", content=question)
    return AgentRun.objects.create(
        conversation=conversation, query=question, status="pending", model="gpt-4o"
    )


def a_tool_call(run: AgentRun, seq: int) -> ToolCallRow:
    return ToolCallRow.objects.create(
        agent_run=run, seq=seq, tool_name="stub_tool", arguments={}, status="ok"
    )


# ---------------------------------------------------------- the dedupe key --


@pytest.mark.parametrize(
    ("item", "expected"),
    [
        (EvidenceItem(source="jira", external_id=" ATLAS-1 ", url="u", title="t"), "ATLAS-1"),
        (EvidenceItem(source="jira", external_id="  ", url=" https://x ", title="t"), "https://x"),
        (EvidenceItem(source="jira", external_id="", url="", title="  a title "), "a title"),
        (EvidenceItem(source="jira", external_id=" ", url="\t", title="\n"), ""),
    ],
)
def test_evidence_key_falls_back_through_external_id_url_title(
    item: EvidenceItem, expected: str
) -> None:
    assert evidence_key(item) == expected


# ------------------------------------------------------- numbering and dedupe --


def test_evidence_is_numbered_per_run_and_deduped_on_source_external_id(user: User) -> None:
    run = a_run(user)
    first, second = a_tool_call(run, 1), a_tool_call(run, 2)

    assert insert_evidence(run.id, first.id, evidence("ATLAS-1"))
    assert insert_evidence(run.id, first.id, evidence("ATLAS-2"))
    assert insert_evidence(run.id, second.id, evidence("ATLAS-3"))

    rows = {row.external_id: row for row in Evidence.objects.filter(agent_run=run)}
    assert [rows[key].seq for key in ("ATLAS-1", "ATLAS-2", "ATLAS-3")] == [1, 2, 3]

    # The fourth item repeats (source, external_id): no new row, and the call
    # that FIRST surfaced it still owns it.
    assert insert_evidence(run.id, second.id, evidence("ATLAS-1"))
    assert Evidence.objects.filter(agent_run=run).count() == 3
    repeated = Evidence.objects.get(agent_run=run, external_id="ATLAS-1")
    assert repeated.seq == 1
    assert repeated.tool_call_id == first.id


@pytest.mark.parametrize(
    "item",
    [
        EvidenceItem(source="", external_id="ATLAS-9"),
        EvidenceItem(source="jira", external_id="  ", url="", title=""),
    ],
)
def test_unidentifiable_evidence_is_dropped_and_logged(
    user: User, caplog: pytest.LogCaptureFixture, item: EvidenceItem
) -> None:
    run = a_run(user)
    call = a_tool_call(run, 1)

    assert insert_evidence(run.id, call.id, item) is False
    assert Evidence.objects.filter(agent_run=run).count() == 0

    from cortex.agent.evidence import record_evidence

    with caplog.at_level(logging.WARNING, logger="cortex.agent.evidence"):
        record_evidence(run.id, call.id, "stub_tool", (item,))
    assert "dropped unidentifiable evidence" in caplog.text


def test_evidence_keeps_the_source_timestamp_it_was_given(user: User) -> None:
    run = a_run(user)
    call = a_tool_call(run, 1)
    when = datetime(2026, 6, 14, 9, 30, tzinfo=UTC)

    insert_evidence(
        run.id, call.id, EvidenceItem(source="jira", external_id="ATLAS-1", timestamp=when)
    )
    assert Evidence.objects.get(agent_run=run).source_timestamp == when


# ------------------------------------------------- the tool_calls projection --


def scripted(*steps: ProviderStep) -> FakeProvider:
    return FakeProvider(*steps)


def tool_calls(*requests: tuple[str, str, str]) -> tuple[ToolCall, ...]:
    return tuple(ToolCall(id=i, name=n, arguments=a) for i, n, a in requests)


def drive(run: AgentRun, provider: FakeProvider, *tools: Any) -> None:
    Orchestrator(
        provider=provider,
        registry=Registry(*tools),
        model="gpt-4o",
        utility_model="gpt-4o-mini",
    ).run(run.id)


def test_a_cache_hit_still_records_a_tool_call_row_with_its_evidence(user: User) -> None:
    """The second, identical call is served from the cache — but a row claiming
    zero evidence for a call that handed the model a document would make the
    trace lie, and re-registering adds no rows."""
    run = a_run(user)
    tool = StubTool(
        behaviour=lambda args: ToolResult(content="ATLAS-1 is blocked", evidence=(evidence(),))
    )
    provider = scripted(
        ProviderStep(kind="tools", tool_calls=tool_calls(("c1", "stub_tool", '{"q":"a"}'))),
        ProviderStep(kind="tools", tool_calls=tool_calls(("c2", "stub_tool", '{"q":"a"}'))),
        ProviderStep(kind="tools", text="blocked on procurement"),
        ProviderStep(kind="tools", text="blocked on procurement"),
        # The citation pass: one evidence row, so the structured call happens.
        ProviderStep(kind="structured", text='{"answer_markdown":"blocked [1]","citations":[]}'),
    )

    drive(run, provider, tool)

    rows = list(ToolCallRow.objects.filter(agent_run=run).order_by("seq"))
    assert [row.evidence_count for row in rows] == [1, 1]
    assert len(tool.calls) == 1
    assert Evidence.objects.filter(agent_run=run).count() == 1


def test_result_summary_is_derived_before_the_untrusted_fence(user: User) -> None:
    run = a_run(user)
    tool = StubTool(behaviour=lambda args: ToolResult(content="ATLAS-1 is blocked on procurement"))
    provider = scripted(
        ProviderStep(kind="tools", tool_calls=tool_calls(("c1", "stub_tool", '{"q":"a"}'))),
        ProviderStep(kind="tools", text="blocked"),
        ProviderStep(kind="tools", text="blocked"),
    )

    drive(run, provider, tool)

    summary = ToolCallRow.objects.get(agent_run=run).result_summary
    assert summary is not None
    assert not summary.startswith("<tool_result")
    assert "blocked on procurement" in summary
