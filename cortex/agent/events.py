"""The `run_events` transcript: types, payloads, and the append.

An append-only log with a gap-free `seq` per run, and the system's only durable
record of *how* an answer was reached. The trace panel streams these rows, and
pause/resume rebuilds the model's transcript from them alone — which is why
payload completeness is a hard requirement: a turn that is not recorded is a
turn a resumed run never saw.
"""

from __future__ import annotations

import json
import uuid
from typing import Any
from uuid import UUID

from django.db import connection
from pydantic import BaseModel

RUN_STARTED = "run_started"
LLM_CALL = "llm_call"
TOOL_CALL_STARTED = "tool_call_started"
TOOL_CALL_FINISHED = "tool_call_finished"
# Written to the database but absent from the browser's listener list; it shows
# in the trace timeline only.
CONTEXT_COMPACTION = "context_compaction"
CITATIONS = "citations"
# Not produced yet — the approval gate arrives with write proposals — but the SSE
# view already closes on it, so the streaming contract does not change later.
RUN_PAUSED = "run_paused"
ANSWER = "answer"
RUN_FINISHED = "run_finished"
RUN_FAILED = "run_failed"

PURPOSE_AGENT_LOOP = "agent_loop"
PURPOSE_TOOL_OUTPUT_SUMMARY = "tool_output_summary"
PURPOSE_CONTEXT_COMPACTION = "context_compaction_summary"
PURPOSE_FINAL_ANSWER = "final_answer"
# Its own value rather than inferred from "is something injected": a resume and
# a completeness check both open with one, and conflating them broke both.
PURPOSE_RESUME = "resume"
PURPOSE_COMPLETENESS_CHECK = "completeness_check"
PURPOSE_ANSWER_CITATIONS = "answer_citations"


class EventMessage(BaseModel):
    role: str
    content: str


class EventToolCall(BaseModel):
    """A model tool-call request as stored in a payload.

    `arguments` is always valid JSON so the payload can be stored as jsonb;
    `arguments_raw` keeps what the model literally emitted when it was not.
    """

    id: str
    name: str
    arguments: Any = None
    arguments_raw: str | None = None


class EventEvidence(BaseModel):
    """A second copy of what the evidence table holds. Both are load-bearing:
    the table is what citations join against, this is what makes a run
    replayable from the log alone."""

    source: str
    external_id: str
    title: str = ""
    url: str = ""
    snippet: str = ""
    timestamp: str | None = None


class EventCitation(BaseModel):
    marker: str
    evidence_id: UUID
    evidence_seq: int
    claim: str = ""


class SourcesPayload(BaseModel):
    mode: str = ""
    # Always a JSON array, never null.
    connected: list[str] = []


class RunStartedPayload(BaseModel):
    conversation_id: UUID
    query: str
    model: str
    max_iterations: int
    system_prompt: str
    tools: list[str]
    sources: SourcesPayload
    history: list[EventMessage]


class LLMCallPayload(BaseModel):
    purpose: str
    model: str
    iteration: int
    # Turns the loop itself added immediately before this call. Omitting them
    # would leave a replay missing the instruction that produced the answer.
    injected_messages: list[EventMessage] | None = None
    message_count: int
    text: str = ""
    tool_calls: list[EventToolCall] = []
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: int = 0


class ToolCallStartedPayload(BaseModel):
    iteration: int
    tool_call_id: str
    tool: str
    arguments: Any = None
    # The dedupe key, kept so a replay can tell a cache hit from a fresh run.
    canonical_arguments: str = ""


class ToolCallFinishedPayload(BaseModel):
    iteration: int
    tool_call_id: str
    tool: str
    # The EXACT text appended to the transcript, after truncation — resuming
    # from the pre-truncation content would replay a conversation never had.
    observation: str
    raw_content_length: int = 0
    truncated: bool = False
    summarized: bool = False
    evidence_count: int = 0
    evidence: list[EventEvidence] | None = None
    status: str = "ok"
    error: str | None = None
    cache_hit: bool = False
    latency_ms: int = 0


class ContextCompactionEntry(BaseModel):
    tool_call_id: str
    content: str
    original_chars: int


class ContextCompactionPayload(BaseModel):
    iteration: int
    tokens_before: int
    tokens_after: int
    budget: int
    compactions: list[ContextCompactionEntry]


class CitationsPayload(BaseModel):
    citations: list[EventCitation] = []
    dropped: int = 0
    evidence_count: int = 0
    skipped: str | None = None


class AnswerPayload(BaseModel):
    answer: str
    iterations: int
    forced: bool


class RunFinishedPayload(BaseModel):
    iterations: int
    tool_calls: int
    input_tokens: int
    output_tokens: int
    latency_ms: int


class RunFailedPayload(BaseModel):
    error: str
    iterations: int
    latency_ms: int


def normalize_args(raw: str) -> Any:
    """Make model-produced arguments safe to store as jsonb.

    An empty or invalid blob becomes `{}` so the payload is always valid JSON —
    a truncated stream yields something like `{"q":`, and embedding that used to
    take a whole run down over one recoverable bad call.
    """
    trimmed = raw.strip()
    if not trimmed:
        return {}
    try:
        return json.loads(trimmed)
    except ValueError:
        return {}


def is_valid_json(raw: str) -> bool:
    try:
        json.loads(raw)
    except ValueError:
        return False
    return True


def to_event_tool_call(call_id: str, name: str, arguments: str) -> EventToolCall:
    """Keep the literal argument text only when it could not be stored as JSON.

    Whitespace is not valid JSON but is also not information, and storing " "
    would replay " " where `normalize_args` already gives a usable `{}`.
    """
    raw = arguments if arguments.strip() and not is_valid_json(arguments) else None
    return EventToolCall(
        id=call_id, name=name, arguments=normalize_args(arguments), arguments_raw=raw
    )


def append_event(run_id: UUID, event_type: str, payload: BaseModel) -> None:
    """Write the next row, computing `seq` inside the INSERT.

    Tracking it in Python would collide with the unique (run, seq) constraint on
    a resumed or retried run. The aggregate is not atomic at READ COMMITTED; the
    constraint turns the race into a loud error rather than a silent gap, and
    the claim keeps one worker per run.
    """
    encoded = json.dumps(payload.model_dump(mode="json", exclude_none=True))
    with connection.cursor() as cursor:
        cursor.execute(
            """
            INSERT INTO run_events (id, agent_run_id, seq, type, payload, created_at)
            SELECT %s, %s, coalesce(max(seq), 0) + 1, %s, %s::jsonb, now()
            FROM run_events WHERE agent_run_id = %s
            """,
            [uuid.uuid4(), run_id, event_type, encoded, run_id],
        )
