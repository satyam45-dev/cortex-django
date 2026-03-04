"""The agent loop.

Ports a deliberately reduced `internal/agent/orchestrator.go`. In `foundation`
the "loop" is a single `generate` call; `agent-loop` replaces the body of
`_answer` and nothing around it changes.

This module knows nothing about Celery. That is the point of it existing
separately from the task that calls it: the loop can be exercised with a
`FakeProvider` and a database, with no broker, no worker and no queue — which is
the same reason the Go build keeps `AgentRunWorker.Work` almost empty.
"""

from __future__ import annotations

import logging
import time
from uuid import UUID

from django.db import transaction
from django.utils import timezone

from cortex import llm
from cortex.agent.prompt import SYSTEM_PROMPT
from cortex.llm import Provider, build_provider, safe_error_message
from cortex.models import AgentRun, Conversation, LLMCall, Message

logger = logging.getLogger(__name__)

# The `purpose` recorded on the llm_calls row for the loop's own reasoning turn.
PURPOSE_AGENT_LOOP = "agent_loop"

# Statuses a run may be claimed from. `running` is admitted on purpose: a task
# retried after a killed worker has to be able to pick its run back up, and
# without it that run would sit `running` forever. Anything terminal matches
# nothing, so a run that already answered cannot be started a second time.
CLAIMABLE_STATUSES = ("pending", "running")


def run_agent(run_id: UUID, provider: Provider | None = None) -> None:
    """Execute one queued agent run.

    Raises only when the failure could not be *recorded*. An ordinary failure —
    the provider is down, the model produced nothing — is written to
    `agent_runs` as `failed` and returns normally, because retrying would spend
    money again to arrive at the same place.
    """
    started = time.monotonic()

    # A conditional UPDATE, never a read-then-write. Two workers handed the same
    # message (a retry, a duplicate enqueue) both run this statement; the
    # database decides which one of them owns the run, and the loser sees zero
    # rows.
    claimed = AgentRun.objects.filter(id=run_id, status__in=CLAIMABLE_STATUSES).update(
        status="running"
    )
    if not claimed:
        logger.info(
            "agent: run already finished or missing, skipping", extra={"run_id": str(run_id)}
        )
        return

    run = AgentRun.objects.select_related("conversation").get(id=run_id)
    provider = provider or build_provider()
    model = run.model or ""

    history = _history(run)

    try:
        call_started = time.monotonic()
        response = provider.generate(
            llm.Request(model=model, system=SYSTEM_PROMPT, messages=history)
        )
        call_ms = _elapsed_ms(call_started)
    # Broad on purpose: every way a provider can fail is terminal for this run,
    # and the classification of what went wrong is safe_error_message's job.
    except Exception as exc:
        reason = safe_error_message(exc)
        _record_failure(run_id, reason, _elapsed_ms(started))
        logger.warning("agent: run failed", extra={"run_id": str(run_id), "reason": reason})
        return

    _record_answer(
        run=run,
        answer=response.text,
        model=model,
        response=response,
        call_ms=call_ms,
        run_ms=_elapsed_ms(started),
    )
    logger.info("agent: run completed", extra={"run_id": str(run_id)})


def _history(run: AgentRun) -> list[llm.Message]:
    """The conversation so far, as provider messages.

    Ordered by `(created_at, id)` rather than by `created_at` alone: Django
    writes `auto_now_add` timestamps in Python, so two messages inserted in the
    same transaction can share one to the microsecond, and an unstable order
    would occasionally hand the model its own answer before the question.

    The user's question is already the last row — the chat handler inserted it
    in the same transaction that queued this run.
    """
    rows = Message.objects.filter(conversation_id=run.conversation_id).order_by("created_at", "id")
    return [llm.Message(role=_role(row.role), content=row.content) for row in rows]


def _role(role: str) -> llm.Role:
    return "assistant" if role == "assistant" else "user"


def _record_answer(
    *,
    run: AgentRun,
    answer: str,
    model: str,
    response: llm.Response,
    call_ms: int,
    run_ms: int,
) -> None:
    """The terminal write-back, in one transaction.

    All of it or none of it: an assistant message with no completed run reads to
    a poller as a run still working while its answer is already on screen, and a
    completed run with no message loses the answer from the conversation.
    """
    now = timezone.now()
    with transaction.atomic():
        # agent_run is set here and not later: it is what lets the frontend
        # resolve this answer's [n] markers through GET /api/runs/{id}/trace
        # once the live event stream is long gone.
        Message.objects.create(
            conversation_id=run.conversation_id,
            role="assistant",
            content=answer,
            agent_run=run,
        )
        LLMCall.objects.create(
            agent_run=run,
            purpose=PURPOSE_AGENT_LOOP,
            model=model,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            latency_ms=call_ms,
        )
        AgentRun.objects.filter(id=run.id).update(
            status="completed",
            answer=answer,
            latency_ms=run_ms,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            finished_at=now,
        )
        # Touched explicitly because the conversation row itself is unchanged:
        # `auto_now` only fires on a save of that model, and the conversation
        # list is ordered by this column.
        Conversation.objects.filter(id=run.conversation_id).update(updated_at=now)


def _record_failure(run_id: UUID, reason: str, run_ms: int) -> None:
    """Record a failed run.

    `reason` must already be safe to persist — see `safe_error_message`. It is
    written to `agent_runs.error` and, later, into the transcript the trace
    panel renders, so a raw provider error (which formats the request URL and
    the upstream response body) must never reach here.
    """
    AgentRun.objects.filter(id=run_id).update(
        status="failed",
        error=reason,
        latency_ms=run_ms,
        finished_at=timezone.now(),
    )


def _elapsed_ms(since: float) -> int:
    return int((time.monotonic() - since) * 1000)
