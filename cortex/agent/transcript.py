"""Rebuilding a run's conversation, and its loop counters, from `run_events`.

Ports `ReconstructTranscript` and `replayProgress`. **This is production code,
not a test helper**, because resuming a run *is* the same operation as replaying
one: a paused run has no in-process state — the worker driving it was released,
possibly hours ago, possibly on a machine that no longer exists.

The same function proves the log is complete. If a rebuilt transcript matches
the one the loop actually used, nothing material went unrecorded.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

from cortex import llm
from cortex.agent.events import (
    CONTEXT_COMPACTION,
    LLM_CALL,
    PURPOSE_COMPLETENESS_CHECK,
    RUN_RESUMED,
    RUN_STARTED,
    TOOL_CALL_FINISHED,
)
from cortex.models import RunEvent


class CorruptTranscript(Exception):
    """The event log cannot be replayed.

    Raised rather than skipped: continuing from a partial conversation would
    have the model reason over a history it never saw, and its answer would cite
    evidence it was never shown.
    """


@dataclass
class Progress:
    """The loop state recovered from a run's event log."""

    iterations: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    tool_calls: int = 0
    tool_successes: int = 0
    # The completeness check already ran, so a resumed run does not spend a
    # second paid call re-reviewing a draft it already reviewed.
    checked: bool = False
    # Action ids whose decision an earlier resume already injected, so a second
    # resume does not tell the model twice.
    reported: set[UUID] = field(default_factory=set)


def reconstruct_transcript(events: Sequence[RunEvent]) -> tuple[str, list[llm.Message]]:
    """Rebuild the system prompt and the message transcript a run showed the model.

    `events` must be ordered by `seq`. The system prompt comes back separately
    because `Request` carries it out of band rather than as a message.
    """
    system = ""
    messages: list[llm.Message] = []

    for event in events:
        payload = _payload(event)

        if event.type == RUN_STARTED:
            # A run can legitimately be claimed more than once — the claim
            # matches pending OR running, so a task retried after a killed
            # worker picks the run back up — and each attempt appends its own
            # run_started. A new one supersedes everything before it; without
            # the reset a resumed run would rebuild as
            # history+attempt1+history+attempt2, a conversation nobody had.
            system = str(payload.get("system_prompt") or "")
            messages = [
                llm.Message(role=_role(item.get("role")), content=str(item.get("content") or ""))
                for item in _items(payload.get("history"))
            ]

        elif event.type == LLM_CALL:
            # Loop-injected turns first: they were appended to the live
            # transcript before this call was made.
            messages.extend(
                llm.Message(role=_role(item.get("role")), content=str(item.get("content") or ""))
                for item in _items(payload.get("injected_messages"))
            )
            calls = _items(payload.get("tool_calls"))
            # A text-only response is the run's final answer — the model's last
            # word rather than a turn the loop fed back in — so replaying it
            # would append a message the loop never sent.
            if not calls:
                continue
            messages.append(
                llm.Message(
                    role="assistant",
                    content=str(payload.get("text") or ""),
                    tool_calls=tuple(
                        llm.ToolCall(
                            id=str(call.get("id") or ""),
                            name=str(call.get("name") or ""),
                            arguments=_arguments(call),
                        )
                        for call in calls
                    ),
                )
            )

        elif event.type == TOOL_CALL_FINISHED:
            messages.append(
                llm.Message(
                    role="tool",
                    content=str(payload.get("observation") or ""),
                    tool_call_id=str(payload.get("tool_call_id") or ""),
                )
            )

        elif event.type == CONTEXT_COMPACTION:
            _substitute(messages, event, payload)

        # Everything else is observability, not conversation. The approval
        # events are worth being explicit about because their absence looks like
        # an omission: a proposal reaches the model as an ordinary tool
        # observation, which tool_call_finished already replays, and a decision
        # reaches it as an injected turn on the next llm_call, which that event
        # already replays. Replaying them here would duplicate every one.

    return system, messages


def replay_progress(events: Sequence[RunEvent]) -> Progress:
    """Recover the loop counters from a run's events.

    The event log is the only source of truth here, deliberately: columns on
    `agent_runs` updated as the loop goes would be a second record that a crash
    between the two writes could leave disagreeing with the transcript — and the
    transcript is what a resumed run reasons from.
    """
    progress = Progress()

    for event in events:
        payload = _payload(event)

        if event.type == RUN_STARTED:
            # A fresh attempt supersedes everything before it, exactly as in the
            # transcript: counting the abandoned attempt's iterations would
            # shorten the resumed run for work the model cannot see.
            progress = Progress()

        elif event.type == LLM_CALL:
            progress.iterations = max(progress.iterations, _int(payload.get("iteration")))
            progress.input_tokens += _int(payload.get("input_tokens"))
            progress.output_tokens += _int(payload.get("output_tokens"))
            if payload.get("purpose") == PURPOSE_COMPLETENESS_CHECK:
                progress.checked = True

        elif event.type == TOOL_CALL_FINISHED:
            progress.tool_calls += 1
            if payload.get("status") == "ok":
                progress.tool_successes += 1

        elif event.type == RUN_RESUMED:
            for decision in _items(payload.get("decisions")):
                action_id = _uuid(decision.get("action_id"))
                if action_id is not None:
                    progress.reported.add(action_id)

    return progress


def _substitute(messages: list[llm.Message], event: RunEvent, payload: dict[str, Any]) -> None:
    """Replace compacted tool messages verbatim, by `tool_call_id`.

    The tool message always exists by now — it was appended by an earlier
    `tool_call_finished`, and events are processed in seq order. A missing one
    means a corrupted log and must raise: silently skipping would hand a resumed
    run a transcript the model never saw.
    """
    for entry in _items(payload.get("compactions")):
        tool_call_id = str(entry.get("tool_call_id") or "")
        content = str(entry.get("content") or "")
        for index, message in enumerate(messages):
            if message.role == "tool" and message.tool_call_id == tool_call_id:
                messages[index] = llm.Message(
                    role="tool", content=content, tool_call_id=tool_call_id
                )
                break
        else:
            raise CorruptTranscript(
                f"context_compaction (seq {event.seq}) references tool call {tool_call_id} "
                "not in transcript"
            )


def _payload(event: RunEvent) -> dict[str, Any]:
    payload = event.payload
    if not isinstance(payload, dict):
        raise CorruptTranscript(f"{event.type} payload (seq {event.seq}) is not an object")
    return payload


def _items(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, dict)]


def _arguments(call: dict[str, Any]) -> str:
    """The literal text the model emitted, when it was not storable as JSON;
    otherwise the round-tripped object."""
    raw = call.get("arguments_raw")
    if isinstance(raw, str) and raw:
        return raw
    return json.dumps(call.get("arguments") if call.get("arguments") is not None else {})


def _role(value: Any) -> llm.Role:
    return "assistant" if value == "assistant" else "user"


def _int(value: Any) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def _uuid(value: Any) -> UUID | None:
    if isinstance(value, UUID):
        return value
    if not isinstance(value, str):
        return None
    try:
        return UUID(value)
    except ValueError:
        return None
