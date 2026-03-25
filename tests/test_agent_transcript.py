"""Rebuilding a run's transcript from `run_events` alone.

The equality test below is the one that must never be cut: `run_events` payloads
have to be complete enough to reconstruct the conversation, because a paused run
has no in-process state and resuming it *is* replaying it. The live transcript is
captured by the `FakeProvider`'s recorded calls, so nothing in the test knows
what the loop did except the loop.
"""

from __future__ import annotations

import json
from typing import Any
from uuid import uuid4

import pytest

from cortex.agent.events import (
    CONTEXT_COMPACTION,
    LLM_CALL,
    PURPOSE_AGENT_LOOP,
    PURPOSE_COMPLETENESS_CHECK,
    PURPOSE_RESUME,
    RUN_RESUMED,
    RUN_STARTED,
    TOOL_CALL_FINISHED,
)
from cortex.agent.orchestrator import Orchestrator
from cortex.agent.transcript import CorruptTranscript, reconstruct_transcript, replay_progress
from cortex.llm import FakeProvider, ProviderStep, ToolCall
from cortex.models import AgentAction, AgentRun, Conversation, Message, RunEvent, User
from cortex.tools import EvidenceItem, Registry, ToolResult
from tests.stubtools import StubTool, StubWriteTool

pytestmark = pytest.mark.django_db

# Big enough to be worth compacting (the guard skips anything under 1000
# characters), small enough that the fixtures stay readable.
LONG = "the vendor contract review is still open. " * 40
OVERSIZED = "a very long tool result. " * 400


def a_run(user: User, question: str = "which Atlas issues are blocked?") -> AgentRun:
    conversation = Conversation.objects.create(user=user, title=question)
    Message.objects.create(conversation=conversation, role="user", content="hello")
    Message.objects.create(
        conversation=conversation, role="assistant", content="hi — ask me about the projects."
    )
    Message.objects.create(conversation=conversation, role="user", content=question)
    return AgentRun.objects.create(
        conversation=conversation, query=question, status="pending", model="gpt-4o"
    )


def calls(*requests: tuple[str, str, str]) -> tuple[ToolCall, ...]:
    return tuple(ToolCall(id=i, name=n, arguments=a) for i, n, a in requests)


def events_of(run: AgentRun) -> list[RunEvent]:
    return list(RunEvent.objects.filter(agent_run=run).order_by("seq"))


def orchestrator(provider: FakeProvider, registry: Registry, **kwargs: Any) -> Orchestrator:
    return Orchestrator(
        provider=provider,
        registry=registry,
        model="gpt-4o",
        utility_model="gpt-4o-mini",
        **kwargs,
    )


# ------------------------------------------------------ the equality test --


def test_a_replayed_transcript_equals_the_one_the_loop_used(user: User) -> None:
    """A full investigation: several tool calls, an oversized result that gets
    summarised, a compaction pass, a pause on a proposed write, a resume, a
    completeness check, an answer and the citation pass."""
    run = a_run(user)

    def search(args: str) -> ToolResult:
        content = OVERSIZED if "oversized" in args else LONG + args
        return ToolResult(
            content=content,
            evidence=(EvidenceItem(source="jira", external_id=f"ATLAS-{len(args)}"),),
        )

    tools = Registry(StubTool(behaviour=search), StubWriteTool())
    provider = FakeProvider(
        # Iteration 1: five reads in one turn, so the rebuild has to keep several
        # tool messages in the right order against the right ids.
        ProviderStep(
            kind="tools",
            text="Let me look.",
            tool_calls=calls(
                ("c1", "stub_tool", '{"q":"oversized"}'),
                ("c2", "stub_tool", '{"q": "two"}'),
                ("c3", "stub_tool", '{"q":"three"}'),
                ("c4", "stub_tool", '{"q":"four"}'),
                ("c5", "stub_tool", '{"q":"five"}'),
            ),
        ),
        # The oversized result's overflow is summarised by the utility model.
        ProviderStep(kind="plain", text="the rest, summarised"),
        # Iteration 2 opens with the context guard shrinking the oldest result.
        ProviderStep(kind="plain", text="an earlier result, compacted"),
        ProviderStep(kind="tools", tool_calls=calls(("c6", "stub_write_tool", "{}"))),
        # --- the run pauses here; a person decides; the run resumes ---
        # The rebuilt transcript is still over budget, so the guard shrinks the
        # next-oldest result before the resumed run's first turn.
        ProviderStep(kind="plain", text="another earlier result, compacted"),
        ProviderStep(kind="tools", text="Here is the draft."),
        ProviderStep(kind="tools", text="Here is the answer."),
        ProviderStep(
            kind="structured",
            text=json.dumps({"answer_markdown": "Here is the answer.", "citations": []}),
        ),
    )

    orchestrator(provider, tools, max_tool_content_chars=2000, context_token_budget=400).run(run.id)

    run.refresh_from_db()
    assert run.status == "awaiting_approval"
    _settle(run)

    orchestrator(provider, tools, max_tool_content_chars=2000, context_token_budget=400).resume(
        run.id
    )

    run.refresh_from_db()
    assert run.status == "completed"
    assert provider.remaining == 0

    # The transcript the loop actually used is the request behind its last
    # generation — every earlier turn is a prefix of it.
    final = provider.calls[-1]
    system, messages = reconstruct_transcript(events_of(run))

    assert system == final.system
    assert len(messages) == len(final.messages), _describe(messages, list(final.messages))
    for index, (rebuilt, live) in enumerate(zip(messages, final.messages, strict=True)):
        assert rebuilt == live, f"message {index} diverged:\n rebuilt {rebuilt}\n live    {live}"

    # Sanity: a real transcript, not two empty lists matching.
    assert len(messages) > 12
    assert any(message.role == "tool" for message in messages)
    assert any(message.tool_calls for message in messages)
    # The pass actually exercised every mechanism it claims to.
    types = [event.type for event in events_of(run)]
    assert CONTEXT_COMPACTION in types
    assert RUN_RESUMED in types


def _settle(run: AgentRun) -> None:
    """Approve and carry out the proposal, the way the endpoints and the write
    task would, so the run becomes resumable."""
    action = AgentAction.objects.get(agent_run=run)
    AgentAction.objects.filter(id=action.id).update(
        status="executed", final_payload=action.proposed_payload, result={"summary": "sent"}
    )


def _describe(rebuilt: list[Any], live: list[Any]) -> str:
    return (
        "\nrebuilt: "
        + ", ".join(m.role for m in rebuilt)
        + "\nlive:    "
        + ", ".join(m.role for m in live)
    )


# ------------------------------------------------------------- the details --


def _event(run: AgentRun, seq: int, event_type: str, payload: dict[str, Any]) -> RunEvent:
    return RunEvent.objects.create(agent_run=run, seq=seq, type=event_type, payload=payload)


def _started(prompt: str, history: list[dict[str, str]]) -> dict[str, Any]:
    return {
        "conversation_id": str(uuid4()),
        "query": "q",
        "model": "gpt-4o",
        "max_iterations": 12,
        "system_prompt": prompt,
        "tools": [],
        "sources": {"mode": "demo", "connected": []},
        "history": history,
    }


def test_a_second_run_started_resets_the_transcript(user: User) -> None:
    """Without the reset a retried run rebuilds as history+attempt1+
    history+attempt2 — a conversation the model never saw."""
    run = a_run(user)
    RunEvent.objects.filter(agent_run=run).delete()
    _event(run, 1, RUN_STARTED, _started("first", [{"role": "user", "content": "one"}]))
    _event(
        run,
        2,
        LLM_CALL,
        {
            "purpose": PURPOSE_AGENT_LOOP,
            "model": "gpt-4o",
            "iteration": 1,
            "message_count": 1,
            "text": "",
            "tool_calls": [{"id": "c1", "name": "t", "arguments": {}}],
        },
    )
    _event(run, 3, RUN_STARTED, _started("second", [{"role": "user", "content": "two"}]))

    system, messages = reconstruct_transcript(events_of(run))

    assert system == "second"
    assert [(m.role, m.content) for m in messages] == [("user", "two")]


def test_a_text_only_llm_call_contributes_no_message(user: User) -> None:
    """The run's final answer is the model's last word, not a turn the loop fed
    back in."""
    run = a_run(user)
    RunEvent.objects.filter(agent_run=run).delete()
    _event(run, 1, RUN_STARTED, _started("s", [{"role": "user", "content": "q"}]))
    _event(
        run,
        2,
        LLM_CALL,
        {
            "purpose": PURPOSE_AGENT_LOOP,
            "model": "gpt-4o",
            "iteration": 1,
            "message_count": 1,
            "text": "the answer",
            "tool_calls": [],
        },
    )

    _, messages = reconstruct_transcript(events_of(run))
    assert [(m.role, m.content) for m in messages] == [("user", "q")]


def test_injected_messages_are_replayed_before_the_assistant_turn(user: User) -> None:
    run = a_run(user)
    RunEvent.objects.filter(agent_run=run).delete()
    _event(run, 1, RUN_STARTED, _started("s", []))
    _event(
        run,
        2,
        LLM_CALL,
        {
            "purpose": PURPOSE_COMPLETENESS_CHECK,
            "model": "gpt-4o",
            "iteration": 2,
            "message_count": 3,
            "injected_messages": [
                {"role": "assistant", "content": "draft"},
                {"role": "user", "content": "check it"},
            ],
            "text": "ok",
            "tool_calls": [{"id": "c1", "name": "t", "arguments": {"q": 1}}],
        },
    )

    _, messages = reconstruct_transcript(events_of(run))
    assert [(m.role, m.content) for m in messages] == [
        ("assistant", "draft"),
        ("user", "check it"),
        ("assistant", "ok"),
    ]
    assert messages[-1].tool_calls[0].name == "t"


def test_a_compaction_substitutes_verbatim_by_tool_call_id(user: User) -> None:
    run = a_run(user)
    RunEvent.objects.filter(agent_run=run).delete()
    _event(run, 1, RUN_STARTED, _started("s", []))
    _event(
        run,
        2,
        TOOL_CALL_FINISHED,
        {"iteration": 1, "tool_call_id": "c1", "tool": "t", "observation": "the original"},
    )
    _event(
        run,
        3,
        CONTEXT_COMPACTION,
        {
            "iteration": 2,
            "tokens_before": 100,
            "tokens_after": 10,
            "budget": 50,
            "compactions": [
                {"tool_call_id": "c1", "content": "the replacement", "original_chars": 12}
            ],
        },
    )

    _, messages = reconstruct_transcript(events_of(run))
    assert [(m.role, m.content) for m in messages] == [("tool", "the replacement")]


def test_a_compaction_for_an_unknown_tool_call_raises(user: User) -> None:
    """Silently skipping would hand a resumed run a transcript the model never
    saw."""
    run = a_run(user)
    RunEvent.objects.filter(agent_run=run).delete()
    _event(run, 1, RUN_STARTED, _started("s", []))
    _event(
        run,
        2,
        CONTEXT_COMPACTION,
        {
            "iteration": 1,
            "tokens_before": 1,
            "tokens_after": 1,
            "budget": 1,
            "compactions": [{"tool_call_id": "missing", "content": "x", "original_chars": 1}],
        },
    )

    with pytest.raises(CorruptTranscript, match="not in transcript"):
        reconstruct_transcript(events_of(run))


def test_the_six_approval_events_contribute_nothing(user: User) -> None:
    """A proposal reaches the model as an ordinary tool observation and a
    decision as an injected turn, so replaying these would duplicate both."""
    run = a_run(user)
    RunEvent.objects.filter(agent_run=run).delete()
    _event(run, 1, RUN_STARTED, _started("s", [{"role": "user", "content": "q"}]))
    for seq, event_type in enumerate(
        [
            "action_proposed",
            "run_paused",
            "action_decided",
            "action_executed",
            "action_failed",
            "run_resumed",
        ],
        start=2,
    ):
        _event(run, seq, event_type, {"action_id": str(uuid4()), "decisions": []})

    _, messages = reconstruct_transcript(events_of(run))
    assert [(m.role, m.content) for m in messages] == [("user", "q")]


# ---------------------------------------------------------------- progress --


def test_replay_progress_recovers_the_loop_counters(user: User) -> None:
    run = a_run(user)
    RunEvent.objects.filter(agent_run=run).delete()
    _event(run, 1, RUN_STARTED, _started("s", []))
    _event(
        run,
        2,
        LLM_CALL,
        {
            "purpose": PURPOSE_AGENT_LOOP,
            "model": "m",
            "iteration": 1,
            "message_count": 1,
            "input_tokens": 100,
            "output_tokens": 10,
        },
    )
    _event(
        run,
        3,
        TOOL_CALL_FINISHED,
        {"iteration": 1, "tool_call_id": "c1", "tool": "t", "observation": "o", "status": "ok"},
    )
    _event(
        run,
        4,
        TOOL_CALL_FINISHED,
        {"iteration": 1, "tool_call_id": "c2", "tool": "t", "observation": "o", "status": "error"},
    )
    _event(
        run,
        5,
        LLM_CALL,
        {
            "purpose": PURPOSE_COMPLETENESS_CHECK,
            "model": "m",
            "iteration": 3,
            "message_count": 1,
            "input_tokens": 50,
            "output_tokens": 5,
        },
    )

    progress = replay_progress(events_of(run))
    assert progress.iterations == 3
    assert progress.input_tokens == 150
    assert progress.output_tokens == 15
    assert progress.tool_calls == 2
    assert progress.tool_successes == 1
    # A resumed run must not spend a second paid call re-reviewing its draft.
    assert progress.checked is True


def test_replay_progress_records_decisions_already_reported(user: User) -> None:
    run = a_run(user)
    RunEvent.objects.filter(agent_run=run).delete()
    action_id = uuid4()
    _event(run, 1, RUN_STARTED, _started("s", []))
    _event(
        run,
        2,
        RUN_RESUMED,
        {
            "iteration": 2,
            "decisions": [
                {
                    "action_id": str(action_id),
                    "action": "gmail.send",
                    "status": "executed",
                    "outcome": "APPROVED AND DONE",
                }
            ],
        },
    )

    assert replay_progress(events_of(run)).reported == {action_id}


def test_a_second_run_started_resets_the_counters(user: User) -> None:
    run = a_run(user)
    RunEvent.objects.filter(agent_run=run).delete()
    _event(run, 1, RUN_STARTED, _started("s", []))
    _event(
        run,
        2,
        LLM_CALL,
        {
            "purpose": PURPOSE_COMPLETENESS_CHECK,
            "model": "m",
            "iteration": 4,
            "message_count": 1,
            "input_tokens": 900,
            "output_tokens": 90,
        },
    )
    _event(run, 3, RUN_STARTED, _started("s", []))
    _event(
        run,
        4,
        LLM_CALL,
        {
            "purpose": PURPOSE_RESUME,
            "model": "m",
            "iteration": 1,
            "message_count": 1,
            "input_tokens": 10,
            "output_tokens": 1,
        },
    )

    progress = replay_progress(events_of(run))
    assert (progress.iterations, progress.input_tokens, progress.checked) == (1, 10, False)
