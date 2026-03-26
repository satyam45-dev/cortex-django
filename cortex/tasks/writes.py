"""The tasks behind the approval gate: perform one approved write, and continue
the run that proposed it.

`execute_write` is the only code in the system that can cause a side effect in
Jira, Notion or a mailbox on the agent's behalf, and it runs nowhere near the
agent loop. Everything it does is downstream of a human having read a payload
and approved it.

The exactly-once property comes from one line: the compare-and-set that moves
the row `approved -> executing` happens BEFORE the upstream call. Celery retries
tasks — that is what makes it reliable — so a retry must find the row already
claimed and send nothing.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any
from uuid import UUID

from celery import shared_task
from django.db import connection, transaction

from cortex.actions import STATUS_APPROVED, STATUS_EXECUTING, ActionRegistry
from cortex.actions import store as action_store
from cortex.actions.settlement import resume_if_settled
from cortex.agent import resume_agent
from cortex.agent.actionevents import record_action_executed, record_action_failed
from cortex.connections.registry import build_registry_builder
from cortex.keys.provider import provider_for_user
from cortex.models import AgentAction
from cortex.tasks.names import (
    AGENT_RUN_QUEUE,
    EXECUTE_WRITE_TASK,
    RESUME_RUN_TASK,
    WRITE_ACTION_QUEUE,
)
from cortex.tools.write import WriteOutcome

logger = logging.getLogger(__name__)

_override: Callable[[UUID], ActionRegistry] | None = None

# Bounds recording an outcome on a connection detached from the task's own
# cancellation.
SETTLE_TIMEOUT_MS = 10_000

INTERRUPTED = (
    "interrupted while being carried out, so whether it took effect is unknown; it was not "
    "retried, because retrying a write that may already have landed is worse than reporting the "
    "uncertainty"
)

NO_LONGER_CAPABLE = (
    'this account can no longer perform "{action}" — the connection it needs was removed or its '
    "writes were switched off after the approval"
)


@shared_task(name=EXECUTE_WRITE_TASK, queue=WRITE_ACTION_QUEUE, bind=True, max_retries=3)
def execute_write(self: Any, action_id: str) -> None:
    """Perform one approved write.

    Raises only when the outcome could not be RECORDED. An upstream failure is
    not a task failure: it is written to the row as `failed`, reported to the
    agent on resume, and shown in the audit view. Retrying it would risk sending
    something twice to fix a problem a person needs to see.
    """
    identifier = UUID(action_id)
    attempt = int(self.request.retries or 0)
    logger.info("write execution started", extra={"action_id": action_id, "attempt": attempt})

    # The owner and the writers are resolved BEFORE the row is claimed, and the
    # order is the whole point. Claiming first means a transient credential
    # failure leaves the row `executing` with nothing sent; the retry then finds
    # `executing` with retries > 0, which is the signature of a crash mid-send,
    # and settles the action as "interrupted, outcome unknown". That spends an
    # approval and files a misleading audit record for a write that provably
    # never left.
    owner_id = _owner_awaiting_execution(identifier)
    if owner_id is None:
        # Nothing to perform: the action is gone, already done, or was never
        # approved. Nothing is sent, which is the entire point.
        return

    # A failure here raises with the row still `approved`, so the retry re-claims
    # cleanly and the approval survives.
    registry = writers_for_user(owner_id)

    claimed = _claim(identifier, attempt)
    if claimed is None:
        return

    writer = registry.get(claimed.action)
    if writer is None:
        _settle(claimed, None, NO_LONGER_CAPABLE.format(action=claimed.action))
        return

    # The fallback is belt and braces — approval stores the final payload — and
    # the proposal is the only other thing anybody ever saw, so it is the only
    # safe one.
    payload = (
        claimed.final_payload if claimed.final_payload is not None else claimed.proposed_payload
    )
    try:
        outcome = writer.execute(json.dumps(payload))
    except Exception as exc:
        logger.error(
            "write execution failed",
            extra={"action_id": action_id, "action": claimed.action, "error": str(exc)},
        )
        _settle(claimed, None, str(exc))
        return

    logger.info("write executed", extra={"action_id": action_id, "action": claimed.action})
    _settle(claimed, outcome, "")


def _owner_awaiting_execution(action_id: UUID) -> UUID | None:
    """The action's owner, when there is anything worth claiming.

    A cheap pre-filter rather than the guard — `_claim` remains the authority —
    that avoids building credentials for nothing. The task runs on behalf of the
    row's own owner; there is no caller identity to check it against.
    """
    row = AgentAction.objects.filter(id=action_id).values("user_id", "status").first()
    if row is None:
        logger.warning(
            "write execution for an action that no longer exists",
            extra={"action_id": str(action_id)},
        )
        return None
    if row["status"] not in (STATUS_APPROVED, STATUS_EXECUTING):
        logger.info(
            "write execution skipped, action is not awaiting execution",
            extra={"action_id": str(action_id), "status": row["status"]},
        )
        return None
    owner: UUID = row["user_id"]
    return owner


def _claim(action_id: UUID, attempt: int) -> AgentAction | None:
    """Move the action `approved -> executing`, or None when there is nothing to
    perform."""
    with transaction.atomic():
        claimed = action_store.begin_executing(action_id)
        if claimed is not None:
            return claimed

        existing = AgentAction.objects.filter(id=action_id).first()
        if existing is None:
            logger.warning(
                "write execution for an action that no longer exists",
                extra={"action_id": str(action_id)},
            )
            return None

        if existing.status == STATUS_EXECUTING and attempt > 0:
            # A previous attempt claimed this row and then died — the retry is
            # the evidence. Whether the write reached the upstream system is
            # genuinely unknown, so it is never re-sent; it is marked failed with
            # that stated plainly, which is the honest thing to tell both the
            # agent and the person who approved it.
            logger.error(
                "write execution was interrupted mid-attempt; not retrying the send",
                extra={"action_id": str(action_id), "attempt": attempt},
            )
            _record_interrupted(existing)
            return None

        logger.info(
            "write execution skipped, action is not awaiting execution",
            extra={"action_id": str(action_id), "status": existing.status},
        )
        return None


def _record_interrupted(row: AgentAction) -> None:
    """Mark a half-performed write failed and unblock its run."""
    failed = action_store.fail(row.id, INTERRUPTED)
    if failed is None:
        return  # somebody else settled it first
    record_action_failed(failed.agent_run_id, failed.id, failed.action, INTERRUPTED)
    resume_if_settled(failed.agent_run_id)


def _settle(row: AgentAction, outcome: WriteOutcome | None, error: str) -> None:
    """Record the outcome of an attempted write and unblock its run.

    One transaction for the row, the event and the resume decision, because they
    are three views of a single fact. A row marked executed whose event was lost
    would leave a gap in the run's timeline; a run resumed before the row was
    updated would be told the wrong outcome.
    """
    with transaction.atomic():
        # Detached from the task's cancellation with its own timeout: the
        # upstream call may already have happened, and failing to record that
        # because a worker is shutting down would leave a sent email looking
        # unsent — the one bookkeeping error that could make a person send it
        # again.
        _bound_settle()
        if outcome is None:
            failed = action_store.fail(row.id, error)
            if failed is None:
                return
            record_action_failed(failed.agent_run_id, failed.id, failed.action, error)
            resume_if_settled(failed.agent_run_id)
            return

        result = {"summary": outcome.summary, "detail": outcome.detail}
        done = action_store.finish(row.id, result)
        if done is None:
            return
        record_action_executed(
            done.agent_run_id, done.id, done.action, outcome.summary, outcome.detail
        )
        resume_if_settled(done.agent_run_id)


def _bound_settle() -> None:
    with connection.cursor() as cursor:
        cursor.execute("SELECT set_config('statement_timeout', %s, true)", [str(SETTLE_TIMEOUT_MS)])


@shared_task(name=RESUME_RUN_TASK, queue=AGENT_RUN_QUEUE, bind=True, max_retries=3)
def resume_run(self: Any, run_id: str) -> None:
    """Continue a paused run once every proposal it was waiting on is decided.

    Almost empty for the same reason `agent_run` is: the interesting behaviour
    lives in the orchestrator, which knows nothing about Celery.
    """
    logger.info(
        "resume run task started", extra={"run_id": run_id, "attempt": self.request.retries}
    )
    resume_agent(
        UUID(run_id),
        provider_for_user=provider_for_user,
        registry_for_user=build_registry_builder().for_user,
    )


def writers_for_user(user_id: UUID) -> ActionRegistry:
    """The executors for one user's approved writes.

    A per-user factory rather than a shared registry because a `Writer` holds
    that user's credentials: the write goes out as them, from their mailbox,
    under their Jira account.
    """
    if _override is not None:
        return _override(user_id)
    return build_registry_builder().writers_for_user(user_id)


@contextmanager
def use_writers(factory: Callable[[UUID], ActionRegistry]) -> Iterator[None]:
    """Substitute the writer factory for the duration of a block.

    An explicit seam rather than monkeypatching, so a test can drive the
    resolve-before-claim ordering with a factory that raises once.
    """
    global _override
    previous = _override
    _override = factory
    try:
        yield
    finally:
        _override = previous
