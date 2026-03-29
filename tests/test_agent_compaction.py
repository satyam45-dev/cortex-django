"""The context guard: shrinking old observations before they are paid for again.

A tool result is not paid for once — it stays in the transcript and is re-sent on
every later iteration — so an investigation that reads five long documents can
price itself out of its own budget. The guard rewrites the oldest observations
and records the replacement verbatim, so the replay invariant survives the
transcript being edited in place.
"""

from __future__ import annotations

from typing import Any

import pytest

from cortex.agent.events import CONTEXT_COMPACTION, LLM_CALL, TOOL_CALL_FINISHED
from cortex.agent.orchestrator import (
    COMPACT_MIN_CHARS,
    ESTIMATE_CHARS_PER_TOKEN,
    KEEP_RECENT_TOOL_MESSAGES,
    Orchestrator,
    estimate_tokens,
)
from cortex.llm import FakeProvider, Message, ProviderStep, ToolCall
from cortex.models import AgentRun, Conversation, RunEvent, User
from cortex.models import Message as MessageRow
from cortex.tools import Registry, ToolResult
from tests.stubtools import StubTool

pytestmark = pytest.mark.django_db

LONG = "the vendor contract review is still open. " * 40
SHORT = "a short result"


def a_run(user: User, question: str = "why is everything late?") -> AgentRun:
    conversation = Conversation.objects.create(user=user, title=question)
    MessageRow.objects.create(conversation=conversation, role="user", content=question)
    return AgentRun.objects.create(
        conversation=conversation, query=question, status="pending", model="gpt-4o"
    )


def calls(*requests: tuple[str, str, str]) -> tuple[ToolCall, ...]:
    return tuple(ToolCall(id=i, name=n, arguments=a) for i, n, a in requests)


def five_reads() -> ProviderStep:
    return ProviderStep(
        kind="tools",
        tool_calls=calls(*[(f"c{index}", "stub_tool", f'{{"q":"{index}"}}') for index in range(5)]),
    )


def drive(run: AgentRun, provider: FakeProvider, *tools: Any, **kwargs: Any) -> None:
    Orchestrator(
        provider=provider,
        registry=Registry(*tools),
        model="gpt-4o",
        utility_model="gpt-4o-mini",
        **kwargs,
    ).run(run.id)


def payloads(run: AgentRun, event_type: str) -> list[dict[str, Any]]:
    return [
        event.payload
        for event in RunEvent.objects.filter(agent_run=run, type=event_type).order_by("seq")
    ]


def answers(text: str = "Because of the vendor.") -> list[ProviderStep]:
    return [ProviderStep(kind="tools", text=text), ProviderStep(kind="tools", text=text)]


# ----------------------------------------------------------- the estimate --


def test_estimate_counts_the_prompt_the_content_and_the_arguments() -> None:
    """Tool-call arguments are re-sent on every iteration just like content."""
    messages = [
        Message(role="user", content="a" * 100),
        Message(
            role="assistant",
            content="b" * 100,
            tool_calls=(ToolCall(id="c1", name="tool", arguments='{"q":"x"}'),),
        ),
    ]
    expected = (40 + 100 + 100 + len("tool") + len('{"q":"x"}')) // ESTIMATE_CHARS_PER_TOKEN
    assert estimate_tokens("s" * 40, messages) == expected


def test_the_estimate_is_a_pure_function_of_its_inputs() -> None:
    assert estimate_tokens("", []) == 0


# --------------------------------------------------------------- the guard --


def test_an_over_budget_transcript_compacts_the_oldest_observation(user: User) -> None:
    run = a_run(user)
    provider = FakeProvider(
        five_reads(),
        ProviderStep(kind="plain", text="the earlier result, summarised"),
        *answers(),
    )

    drive(
        run,
        provider,
        StubTool(behaviour=lambda args: ToolResult(content=LONG + args)),
        context_token_budget=400,
    )

    compaction = payloads(run, CONTEXT_COMPACTION)[0]
    assert compaction["budget"] == 400
    assert compaction["tokens_after"] < compaction["tokens_before"]

    entries = compaction["compactions"]
    # Only the oldest: the newest four are what the model is reasoning about.
    assert [entry["tool_call_id"] for entry in entries] == ["c0"]
    replacement = entries[0]["content"]
    assert replacement.startswith('<tool_result compacted="true" trust="untrusted">')
    assert "[compacted: summary of an earlier tool result," in replacement.split("\n")[1]
    assert "the earlier result, summarised" in replacement


def test_the_newest_observations_are_never_touched(user: User) -> None:
    run = a_run(user)
    provider = FakeProvider(
        five_reads(),
        ProviderStep(kind="plain", text="summary"),
        *answers(),
    )

    drive(
        run,
        provider,
        StubTool(behaviour=lambda args: ToolResult(content=LONG + args)),
        context_token_budget=400,
    )

    compacted = {
        entry["tool_call_id"]
        for payload in payloads(run, CONTEXT_COMPACTION)
        for entry in payload["compactions"]
    }
    recent = {f"c{index}" for index in range(5 - KEEP_RECENT_TOOL_MESSAGES, 5)}
    assert compacted.isdisjoint(recent)


def test_a_short_observation_is_never_compacted(user: User) -> None:
    """Paying a utility-model call to shrink a few hundred characters saves
    nothing."""
    assert len(SHORT) < COMPACT_MIN_CHARS
    run = a_run(user)
    provider = FakeProvider(five_reads(), *answers())

    drive(
        run,
        provider,
        StubTool(behaviour=lambda args: ToolResult(content=SHORT)),
        context_token_budget=1,
    )

    # Over budget with nothing safe to shrink: the guard logs and carries on, and
    # the iteration cap still bounds the run.
    assert payloads(run, CONTEXT_COMPACTION) == []
    run.refresh_from_db()
    assert run.status == "completed"


def test_a_failing_summarizer_hard_cuts_and_the_run_continues(user: User) -> None:
    """The guard has to keep working exactly when the provider is degraded."""
    run = a_run(user)
    provider = FakeProvider(
        five_reads(),
        ProviderStep(kind="plain", error=RuntimeError("utility model is down")),
        *answers(),
    )

    drive(
        run,
        provider,
        StubTool(behaviour=lambda args: ToolResult(content=LONG + args)),
        context_token_budget=400,
    )

    run.refresh_from_db()
    assert run.status == "completed"
    replacement = payloads(run, CONTEXT_COMPACTION)[0]["compactions"][0]["content"]
    assert "the rest of this result was dropped during compaction" in replacement


def test_the_recorded_replacement_is_byte_identical_to_the_live_transcript(user: User) -> None:
    """Replay is a verbatim substitution, so the two must not be able to
    differ."""
    run = a_run(user)
    provider = FakeProvider(
        five_reads(),
        ProviderStep(kind="plain", text="summarised"),
        *answers(),
    )

    drive(
        run,
        provider,
        StubTool(behaviour=lambda args: ToolResult(content=LONG + args)),
        context_token_budget=400,
    )

    recorded = payloads(run, CONTEXT_COMPACTION)[0]["compactions"][0]
    # The transcript the model saw on the call after the compaction.
    after = next(call for call in provider.calls[2:] if call.kind == "tools")
    live = next(
        message
        for message in after.messages
        if message.role == "tool" and message.tool_call_id == recorded["tool_call_id"]
    )
    assert live.content == recorded["content"]


def test_a_re_issued_call_gets_the_full_original_back_under_a_new_id(user: User) -> None:
    """A model re-issuing a call whose result was summarised away is signalling
    the summary was not enough, so the cache hands back the original — and it
    does so through the normal event, under a new id, so replay stays exact."""
    run = a_run(user)
    provider = FakeProvider(
        five_reads(),
        ProviderStep(kind="plain", text="summarised"),
        # The same arguments as c0, so the dedupe cache answers it.
        ProviderStep(kind="tools", tool_calls=calls(("c9", "stub_tool", '{"q":"0"}'))),
        *answers(),
    )
    tool = StubTool(behaviour=lambda args: ToolResult(content=LONG + args))

    drive(run, provider, tool, context_token_budget=400)

    finished = {p["tool_call_id"]: p for p in payloads(run, TOOL_CALL_FINISHED)}
    assert finished["c9"]["cache_hit"] is True
    assert "compacted" not in finished["c9"]["observation"]
    assert LONG in finished["c9"]["observation"]
    # The upstream was reached five times, not six.
    assert len(tool.calls) == 5


def test_the_guard_runs_before_the_forced_answer_too(user: User) -> None:
    """The transcript is at its longest right there."""
    run = a_run(user)
    provider = FakeProvider(
        five_reads(),
        ProviderStep(kind="plain", text="summarised"),
        ProviderStep(kind="plain", text="best effort"),
    )

    drive(
        run,
        provider,
        StubTool(behaviour=lambda args: ToolResult(content=LONG + args)),
        context_token_budget=400,
        max_iterations=1,
    )

    run.refresh_from_db()
    assert run.status == "completed"
    purposes = [payload["purpose"] for payload in payloads(run, LLM_CALL)]
    assert purposes.count("context_compaction_summary") == 1
    assert purposes[-1] == "final_answer"
