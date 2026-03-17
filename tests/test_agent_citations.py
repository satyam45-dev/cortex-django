"""The citation pass: the pure validator, and the five ways it degrades.

The governing property is that the pass can never fail the run. By the time it
runs, a dozen paid calls have already produced a usable answer, so every failure
path stores the uncited draft and records why.
"""

from __future__ import annotations

from typing import Any

import pytest

from cortex.agent.citations import (
    SKIPPED_CALL_FAILED,
    SKIPPED_EMPTY_ANSWER,
    SKIPPED_NO_EVIDENCE,
    SKIPPED_UNPARSEABLE,
    CitationDraft,
    DraftCitation,
    apply_citations,
    render_evidence,
    tidy_after_removal,
)
from cortex.agent.events import CITATIONS, LLM_CALL, PURPOSE_ANSWER_CITATIONS
from cortex.agent.orchestrator import Orchestrator
from cortex.llm import FakeProvider, ProviderStep, ToolCall
from cortex.models import AgentRun, Citation, Conversation, Evidence, Message, RunEvent, User
from cortex.tools import Registry, ToolResult
from tests.stubtools import StubTool, evidence

pytestmark = pytest.mark.django_db


def draft(answer: str, *citations: tuple[str, Any, str]) -> CitationDraft:
    return CitationDraft(
        answer_markdown=answer,
        citations=[DraftCitation(marker=m, evidence_id=e, claim=c) for m, e, c in citations],
    )


# ---------------------------------------------------------- the validator --


@pytest.mark.parametrize(
    "evidence_id",
    [0, 5, "two", None, True, 2.5],
)
def test_a_citation_outside_the_evidence_range_is_dropped(evidence_id: Any) -> None:
    """The hallucinated-citation guard: the model is perfectly capable of citing
    evidence [9] in a run that gathered four items."""
    answer, resolved, dropped = apply_citations(draft("A claim [1].", ("[1]", evidence_id, "")), 4)

    assert resolved == []
    assert dropped == 1
    assert answer == "A claim."


def test_a_non_numeric_marker_is_dropped() -> None:
    _, resolved, dropped = apply_citations(draft("A claim [1].", ("[x]", 1, "")), 4)

    assert resolved == []
    assert dropped == 1


def test_markers_are_renumbered_in_order_of_appearance() -> None:
    answer, resolved, dropped = apply_citations(
        draft(
            "First [7]. Second [3]. Third [7] again. Fourth [5].",
            ("[7]", 2, "first"),
            ("[3]", 4, "second"),
            ("[5]", 1, "fourth"),
        ),
        4,
    )

    assert answer == "First [1]. Second [2]. Third [1] again. Fourth [3]."
    assert [(c.marker, c.evidence_seq) for c in resolved] == [("[1]", 2), ("[2]", 4), ("[3]", 1)]
    assert dropped == 0


def test_a_repeated_marker_resolves_to_the_first_citation_and_counts_as_dropped() -> None:
    """One marker cannot cite two things, so the first wins."""
    answer, resolved, dropped = apply_citations(
        draft("A claim [2].", ("[2]", 1, "first"), ("[2]", 3, "second")), 4
    )

    assert answer == "A claim [1]."
    assert [(c.evidence_seq, c.claim) for c in resolved] == [(1, "first")]
    assert dropped == 1


def test_an_unbacked_marker_is_removed_and_the_whitespace_tidied() -> None:
    answer, resolved, dropped = apply_citations(draft("the answer [4]."), 4)

    assert answer == "the answer."
    assert resolved == []
    assert dropped == 0


def test_a_citation_never_placed_in_the_text_is_dropped() -> None:
    """It cannot be rendered, so persisting it would put a row in the trace that
    no part of the answer points at."""
    answer, resolved, dropped = apply_citations(
        draft("Only one marker [1].", ("[1]", 1, ""), ("[2]", 2, "")), 4
    )

    assert answer == "Only one marker [1]."
    assert len(resolved) == 1
    assert dropped == 1


def test_tidying_leaves_indented_markdown_structure_alone() -> None:
    """A rule collapsing runs of spaces anywhere would re-indent a nested list
    item up to its parent and turn a four-space code block into a paragraph."""
    original = "Findings [9] here.\n\n    def f():\n        return 1\n\n- top\n  - nested\n"

    answer, _, _ = apply_citations(draft(original), 4)

    assert answer == "Findings here.\n\n    def f():\n        return 1\n\n- top\n  - nested\n"
    assert tidy_after_removal("    indented") == "    indented"
    assert tidy_after_removal("  - nested item") == "  - nested item"


def test_render_evidence_numbers_each_row_by_its_seq(user: User) -> None:
    run = a_run(user)
    Evidence.objects.create(
        agent_run=run,
        seq=1,
        source="jira",
        external_id="ATLAS-12",
        title="Integrate refunds API",
        snippet="blocked on procurement",
    )
    Evidence.objects.create(agent_run=run, seq=2, source="notion", external_id="page-1")

    rendered = render_evidence(list(Evidence.objects.filter(agent_run=run).order_by("seq")))

    assert rendered == (
        "[1] jira ATLAS-12 — Integrate refunds API\n    blocked on procurement\n[2] notion page-1\n"
    )


# ------------------------------------------------------------- the run --


def a_run(user: User, question: str = "why is ATLAS-1 blocked?") -> AgentRun:
    conversation = Conversation.objects.create(user=user, title=question)
    Message.objects.create(conversation=conversation, role="user", content=question)
    return AgentRun.objects.create(
        conversation=conversation, query=question, status="pending", model="gpt-4o"
    )


def tool_calls(*requests: tuple[str, str, str]) -> tuple[ToolCall, ...]:
    return tuple(ToolCall(id=i, name=n, arguments=a) for i, n, a in requests)


def citing_tool() -> StubTool:
    return StubTool(
        behaviour=lambda args: ToolResult(content="ATLAS-1 is blocked", evidence=(evidence(),))
    )


def investigation(*closing: ProviderStep) -> FakeProvider:
    """Two tool-bearing turns and the completeness check, then whatever the test
    wants the citation call to do."""
    return FakeProvider(
        ProviderStep(kind="tools", tool_calls=tool_calls(("c1", "stub_tool", '{"q":"a"}'))),
        ProviderStep(kind="tools", text="ATLAS-1 is blocked on procurement"),
        ProviderStep(kind="tools", text="ATLAS-1 is blocked on procurement"),
        *closing,
    )


def drive(run: AgentRun, provider: FakeProvider, *tools: Any) -> None:
    Orchestrator(
        provider=provider,
        registry=Registry(*tools),
        model="gpt-4o",
        utility_model="gpt-4o-mini",
    ).run(run.id)


def citations_payload(run: AgentRun) -> dict[str, Any]:
    event = RunEvent.objects.get(agent_run=run, type=CITATIONS)
    assert isinstance(event.payload, dict)
    return event.payload


def test_the_citation_pass_rewrites_the_answer_and_persists_its_rows(user: User) -> None:
    run = a_run(user)
    provider = investigation(
        ProviderStep(
            kind="structured",
            text=(
                '{"answer_markdown":"ATLAS-1 is blocked on procurement [4].",'
                '"citations":[{"marker":"[4]","evidence_id":1,"claim":"blocked on procurement"}]}'
            ),
        )
    )

    drive(run, provider, citing_tool())

    run.refresh_from_db()
    assert run.status == "completed"
    assert run.answer == "ATLAS-1 is blocked on procurement [1]."

    row = Citation.objects.get(agent_run=run)
    assert row.marker == "[1]"
    assert row.claim_text == "blocked on procurement"
    assert row.evidence_id == Evidence.objects.get(agent_run=run, seq=1).id

    payload = citations_payload(run)
    assert payload["dropped"] == 0
    assert payload["evidence_count"] == 1
    # Absent, not empty: "nothing was citable" and "the pass never ran" look
    # identical from the outside and only one is a problem.
    assert "skipped" not in payload
    assert payload["citations"][0]["evidence_seq"] == 1


@pytest.mark.parametrize(
    ("step", "expected"),
    [
        (ProviderStep(kind="structured", error=RuntimeError("boom")), SKIPPED_CALL_FAILED),
        (ProviderStep(kind="structured", text="not json at all"), SKIPPED_UNPARSEABLE),
        (ProviderStep(kind="structured", text='{"answer_markdown":"  "}'), SKIPPED_EMPTY_ANSWER),
    ],
)
def test_the_citation_pass_degrades_to_the_uncited_draft(
    user: User, step: ProviderStep, expected: str
) -> None:
    run = a_run(user)

    drive(run, investigation(step), citing_tool())

    run.refresh_from_db()
    assert run.status == "completed"
    assert run.answer == "ATLAS-1 is blocked on procurement"
    assert Citation.objects.filter(agent_run=run).count() == 0

    payload = citations_payload(run)
    assert payload["skipped"] == expected
    # Captured as the rows load, so a failure after that point still reports how
    # much evidence the run actually had.
    assert payload["evidence_count"] == 1


def test_a_run_with_no_evidence_makes_no_structured_call_at_all(user: User) -> None:
    run = a_run(user)
    provider = investigation()

    drive(run, provider, StubTool())

    run.refresh_from_db()
    assert run.status == "completed"
    assert citations_payload(run)["skipped"] == SKIPPED_NO_EVIDENCE
    assert citations_payload(run)["evidence_count"] == 0
    assert [call.kind for call in provider.calls] == ["tools", "tools", "tools"]


def test_the_injected_citation_turns_are_recorded_and_the_evidence_is_fenced(user: User) -> None:
    """Pause/resume rebuilds the transcript from these events, so a turn that
    entered the conversation unrecorded makes the replay diverge."""
    run = a_run(user)
    provider = investigation(
        ProviderStep(kind="structured", text='{"answer_markdown":"cited","citations":[]}')
    )

    drive(run, provider, citing_tool())

    event = [
        e
        for e in RunEvent.objects.filter(agent_run=run, type=LLM_CALL).order_by("seq")
        if e.payload["purpose"] == PURPOSE_ANSWER_CITATIONS
    ]
    assert len(event) == 1
    injected = event[0].payload["injected_messages"]
    assert [m["role"] for m in injected] == ["assistant", "user"]
    assert injected[0]["content"] == "ATLAS-1 is blocked on procurement"
    assert '<evidence trust="untrusted">' in injected[1]["content"]
    assert "[1] jira ATLAS-1" in injected[1]["content"]


def test_citations_land_atomically_with_the_answer(
    user: User, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A marker whose row was never written points at nothing, so either both
    land or neither does."""
    run = a_run(user)
    provider = investigation(
        ProviderStep(
            kind="structured",
            text=(
                '{"answer_markdown":"One [1] and two [2].",'
                '"citations":[{"marker":"[1]","evidence_id":1,"claim":"a"},'
                '{"marker":"[2]","evidence_id":1,"claim":"b"}]}'
            ),
        )
    )

    from cortex.agent import orchestrator as orchestrator_module

    real_create = orchestrator_module.CitationRow.objects.create
    seen: list[int] = []

    def fail_on_the_second(**kwargs: Any) -> Any:
        seen.append(1)
        if len(seen) == 2:
            raise RuntimeError("citation write failed")
        return real_create(**kwargs)

    monkeypatch.setattr(orchestrator_module.CitationRow.objects, "create", fail_on_the_second)

    drive(run, provider, citing_tool())

    run.refresh_from_db()
    assert run.status == "failed"
    assert run.answer is None
    assert Citation.objects.filter(agent_run=run).count() == 0
    assert not RunEvent.objects.filter(agent_run=run, type=CITATIONS).exists()
    assert not Message.objects.filter(conversation=run.conversation, role="assistant").exists()
