"""The tasks behind the approval gate: perform one approved write, and continue the run that
proposed it.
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
    """Perform one approved write."""
    identifier = UUID(action_id)
    attempt = int(self.request.retries or 0)
    logger.info("write execution started", extra={"action_id": action_id, "attempt": attempt})

    # Resolved BEFORE the claim: claiming first makes a credential failure look
    # like a crash mid-send, spending the approval on a write that never left.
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

    # Belt and braces: approval stores the final payload, and the proposal is the
    # only other thing anybody saw, so it is the only safe fallback.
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
    """The action's owner, when there is anything worth claiming."""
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
            # A previous attempt claimed this row and died. Whether the write
            # reached the upstream is unknown, so it is failed rather than re-sent.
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
    """Record the outcome of an attempted write and unblock its run."""
    with transaction.atomic():
        # Its own timeout, detached from the task's cancellation: a sent email
        # recorded as unsent is the one error that makes a person send it twice.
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
    """Continue a paused run once every proposal it was waiting on is decided."""
    logger.info(
        "resume run task started", extra={"run_id": run_id, "attempt": self.request.retries}
    )
    resume_agent(
        UUID(run_id),
        provider_for_user=provider_for_user,
        registry_for_user=build_registry_builder().for_user,
    )


def writers_for_user(user_id: UUID) -> ActionRegistry:
    """The executors for one user's approved writes."""
    if _override is not None:
        return _override(user_id)
    return build_registry_builder().writers_for_user(user_id)


@contextmanager
def use_writers(factory: Callable[[UUID], ActionRegistry]) -> Iterator[None]:
    """Substitute the writer factory for the duration of a block."""
    global _override
    previous = _override
    _override = factory
    try:
        yield
    finally:
        _override = previous
