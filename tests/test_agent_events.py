"""The `run_events` log: sequencing, argument storage, and whether the payloads
are complete enough to rebuild the transcript the model actually saw."""

from __future__ import annotations

import json
from typing import Any

import pytest
from django.db import transaction

from cortex.agent.events import (
    LLM_CALL,
    RUN_STARTED,
    TOOL_CALL_FINISHED,
    TOOL_CALL_STARTED,
    AnswerPayload,
    append_event,
    normalize_args,
    to_event_tool_call,
)
from cortex.llm import FakeProvider, ProviderStep, ToolCall
from cortex.llm import Message as LLMMessage
from cortex.models import AgentRun, RunEvent, User
from tests.stubtools import StubTool
from tests.test_agent_loop import a_run, answers, calls, drive, payloads

pytestmark = pytest.mark.django_db


# --------------------------------------------------------------- sequence --


def test_seq_starts_at_one_and_is_gap_free(user: User) -> None:
    run = a_run(user)
    provider = FakeProvider(
        ProviderStep(kind="tools", tool_calls=calls(("c1", "stub_tool", '{"q": "x"}'))),
        *answers("done"),
    )

    drive(run, provider, StubTool())

    seqs = list(
        RunEvent.objects.filter(agent_run=run).order_by("seq").values_list("seq", flat=True)
    )
    assert seqs == list(range(1, len(seqs) + 1))


def test_two_events_in_one_transaction_get_consecutive_seqs(user: User) -> None:
    """The number is computed inside the INSERT, not tracked in Python."""
    run = a_run(user)
    with transaction.atomic():
        append_event(run.id, "answer", AnswerPayload(answer="a", iterations=1, forced=False))
        append_event(run.id, "answer", AnswerPayload(answer="b", iterations=2, forced=False))

    rows = RunEvent.objects.filter(agent_run=run).order_by("seq")
    assert [r.seq for r in rows] == [1, 2]
    assert [r.payload["answer"] for r in rows] == ["a", "b"]


def test_a_second_claim_continues_the_transcript_rather_than_renumbering(user: User) -> None:
    """A task retried after a killed worker appends its own run_started; the
    unique (run, seq) constraint is what would catch a restart from 1."""
    run = a_run(user)
    drive(run, FakeProvider(*answers("first")), StubTool())
    first_count = RunEvent.objects.filter(agent_run=run).count()

    AgentRun.objects.filter(id=run.id).update(status="running")
    drive(run, FakeProvider(*answers("second")), StubTool())

    seqs = list(
        RunEvent.objects.filter(agent_run=run).order_by("seq").values_list("seq", flat=True)
    )
    assert seqs == list(range(1, len(seqs) + 1))
    assert len(seqs) > first_count
    assert RunEvent.objects.filter(agent_run=run, type=RUN_STARTED).count() == 2


# -------------------------------------------------------------- arguments --


def test_malformed_arguments_are_stored_as_an_object_and_kept_raw(user: User) -> None:
    """A truncated stream yields something like `{"q":`, and embedding that used
    to take a whole run down over one recoverable bad call."""
    run = a_run(user)
    provider = FakeProvider(
        ProviderStep(kind="tools", tool_calls=calls(("c1", "stub_tool", '{"q":'))),
        *answers("recovered"),
    )

    drive(run, provider, StubTool())

    recorded = payloads(run, LLM_CALL)[0]["tool_calls"][0]
    assert recorded["arguments"] == {}
    assert recorded["arguments_raw"] == '{"q":'
    assert payloads(run, TOOL_CALL_STARTED)[0]["arguments"] == {}


def test_whitespace_arguments_keep_no_raw_copy() -> None:
    """Whitespace is not valid JSON but is also not information, and storing it
    would replay " " where the normalised form already gives a usable `{}`."""
    call = to_event_tool_call("c1", "stub_tool", "   ")
    assert call.arguments == {}
    assert call.arguments_raw is None


def test_valid_arguments_keep_no_raw_copy() -> None:
    call = to_event_tool_call("c1", "stub_tool", '{"q": "x"}')
    assert call.arguments == {"q": "x"}
    assert call.arguments_raw is None


@pytest.mark.parametrize(
    ("raw", "expected"), [("", {}), ("   ", {}), ("nonsense", {}), ('{"a":1}', {"a": 1})]
)
def test_normalize_args_always_yields_storable_json(raw: str, expected: Any) -> None:
    assert normalize_args(raw) == expected


# ------------------------------------------------------- reconstructability --


def rebuild(run: AgentRun) -> tuple[str, list[LLMMessage]]:
    """Rebuild the transcript from the events alone.

    The real reconstruction ships with pause/resume; this is the payload-shape
    precondition it depends on.
    """
    system = ""
    messages: list[LLMMessage] = []
    for event in RunEvent.objects.filter(agent_run=run).order_by("seq"):
        payload = event.payload
        if event.type == RUN_STARTED:
            # A new run_started supersedes everything before it, or a reclaimed
            # run rebuilds as history+attempt1+history+attempt2.
            system = payload["system_prompt"]
            messages = [
                LLMMessage(role=m["role"], content=m["content"]) for m in payload["history"]
            ]
        elif event.type == LLM_CALL:
            for injected in payload.get("injected_messages") or []:
                messages.append(LLMMessage(role=injected["role"], content=injected["content"]))
            # A text-only response is the model's last word, not a turn the loop
            # fed back in.
            if not payload["tool_calls"]:
                continue
            messages.append(
                LLMMessage(
                    role="assistant",
                    content=payload["text"],
                    tool_calls=tuple(_replayed_call(call) for call in payload["tool_calls"]),
                )
            )
        elif event.type == TOOL_CALL_FINISHED:
            messages.append(
                LLMMessage(
                    role="tool",
                    content=payload["observation"],
                    tool_call_id=payload["tool_call_id"],
                )
            )
    return system, messages


def _replayed_call(call: dict[str, Any]) -> ToolCall:
    raw = call.get("arguments_raw")
    return ToolCall(
        id=call["id"],
        name=call["name"],
        arguments=raw if raw else json.dumps(call["arguments"]),
    )


def test_the_events_rebuild_the_transcript_the_loop_actually_used(user: User) -> None:
    """If the rebuild matches, nothing material went unrecorded — which is the
    precondition pause/resume is built on."""
    run = a_run(user, "why did the launch move?")
    provider = FakeProvider(
        ProviderStep(
            kind="tools",
            text="looking",
            tool_calls=calls(
                ("c1", "stub_tool", '{"q": "launch"}'),
                ("c2", "missing_tool", "{}"),
            ),
        ),
        ProviderStep(kind="tools", tool_calls=calls(("c3", "stub_tool", '{"q": "vendor"}'))),
        ProviderStep(kind="tools", text="a draft answer"),
        ProviderStep(kind="tools", text="the checked answer"),
    )

    drive(run, provider, StubTool())

    system, rebuilt = rebuild(run)
    final = provider.calls[-1]

    assert system == final.system
    assert [(m.role, m.content, m.tool_call_id) for m in rebuilt] == [
        (m.role, m.content, m.tool_call_id) for m in final.messages
    ]
    assert [[(c.id, c.name) for c in m.tool_calls] for m in rebuilt] == [
        [(c.id, c.name) for c in m.tool_calls] for m in final.messages
    ]


def test_the_rebuild_includes_the_completeness_check_turns(user: User) -> None:
    """A replay missing them would be missing the very answer the check was
    reviewing."""
    run = a_run(user)
    provider = FakeProvider(
        ProviderStep(kind="tools", text="first draft"),
        ProviderStep(kind="tools", text="final"),
    )

    drive(run, provider, StubTool())

    _, rebuilt = rebuild(run)
    assert [m.content for m in rebuilt][-2:] == [
        "first draft",
        rebuilt[-1].content,
    ]
    assert rebuilt[-2].role == "assistant"
