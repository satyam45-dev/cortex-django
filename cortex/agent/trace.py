"""The trace: everything a run did, in one JSON document.

Assembled here, not in the API layer, because the payload shapes are defined in
this package and a second decoder there would drift. The timeline carries each
payload verbatim for the same reason: re-projecting it lets the trace and the
replay disagree about what happened.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

from cortex.agent.events import LLM_CALL, RUN_FAILED, RUN_FINISHED, TOOL_CALL_STARTED
from cortex.models import AgentRun, Citation, Evidence, RunEvent, ToolCall


def rfc3339(value: datetime | None) -> str | None:
    """UTC with a `Z`. A null timestamp stays null: "not finished" and "finished
    in the year 1" are different claims."""
    if value is None:
        return None
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")


def assemble_trace(
    run: AgentRun,
    events: Sequence[RunEvent],
    tool_calls: Sequence[ToolCall],
    evidence: Sequence[Evidence],
    citations: Sequence[Citation],
) -> dict[str, Any]:
    """Build the trace for one run from its rows.

    Pure: no database, no clock. Everything it needs is passed in, which is what
    lets the assembly be tested against a hand-built event list as well as
    against a real run. `events` must be ordered by seq, and each citation must
    carry its joined `evidence`.
    """
    return {
        "run_id": str(run.id),
        "conversation_id": str(run.conversation_id),
        "query": run.query,
        "status": run.status,
        "model": run.model,
        "answer": run.answer,
        "error": run.error,
        "created_at": rfc3339(run.created_at),
        "finished_at": rfc3339(run.finished_at),
        "totals": trace_totals(run, events),
        "timeline": [
            {
                "seq": event.seq,
                "type": event.type,
                "at": rfc3339(event.created_at),
                "payload": event.payload,
            }
            for event in events
        ],
        "tool_calls": [
            {
                "seq": call.seq,
                "tool": call.tool_name,
                "arguments": call.arguments,
                "result_summary": call.result_summary,
                "evidence_count": call.evidence_count,
                "latency_ms": call.latency_ms,
                "status": call.status,
                "error": call.error,
                "at": rfc3339(call.created_at),
            }
            for call in tool_calls
        ],
        "evidence": [_evidence(item) for item in evidence],
        "citations": [_citation(item) for item in citations],
    }


def trace_totals(run: AgentRun, events: Sequence[RunEvent]) -> dict[str, int]:
    """Derive the run's cost.

    The terminal event beats the counted events, and the `agent_runs` row beats
    both — those are the billed numbers, and a summarization call outside the
    transcript adds to them. Counting is a real fallback, not a defensive one:
    a failed or in-flight run has no terminal event to read.
    """
    iterations = tool_calls = llm_calls = input_tokens = output_tokens = latency_ms = 0

    for event in events:
        payload = event.payload if isinstance(event.payload, dict) else {}
        if event.type == LLM_CALL:
            llm_calls += 1
            input_tokens += _int(payload.get("input_tokens"))
            output_tokens += _int(payload.get("output_tokens"))
            iterations = max(iterations, _int(payload.get("iteration")))
        elif event.type == TOOL_CALL_STARTED:
            tool_calls += 1
        elif event.type in (RUN_FINISHED, RUN_FAILED):
            iterations = _int(payload.get("iterations"))
            latency_ms = _int(payload.get("latency_ms"))

    if run.input_tokens is not None:
        input_tokens = run.input_tokens
    if run.output_tokens is not None:
        output_tokens = run.output_tokens
    if run.latency_ms is not None:
        latency_ms = run.latency_ms

    return {
        "iterations": iterations,
        "tool_calls": tool_calls,
        "llm_calls": llm_calls,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "latency_ms": latency_ms,
    }


def _evidence(item: Evidence) -> dict[str, Any]:
    """`seq` is the citation number: a [n] marker resolves to the item with
    `seq == n`."""
    return {
        "id": str(item.id),
        "seq": item.seq,
        "source": item.source,
        "external_id": item.external_id,
        "title": item.title,
        "url": item.url,
        "snippet": item.snippet,
        "source_timestamp": rfc3339(item.source_timestamp),
        "tool_call_id": str(item.tool_call_id) if item.tool_call_id else None,
    }


def _citation(item: Citation) -> dict[str, Any]:
    """A marker in the answer bound to the evidence behind it, flattened so the
    client can render a chip without a second lookup."""
    source = item.evidence
    return {
        "marker": item.marker,
        "claim": item.claim_text,
        "evidence_id": str(source.id),
        "evidence_seq": source.seq,
        "source": source.source,
        "external_id": source.external_id,
        "title": source.title,
        "url": source.url,
        "snippet": source.snippet,
        "source_timestamp": rfc3339(source.source_timestamp),
    }


def _int(value: Any) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else 0
