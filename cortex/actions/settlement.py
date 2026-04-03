"""Deciding, in one place, whether a settled action releases its run.

Under READ COMMITTED, two actions settling at once each see the other's
pre-commit state, both count one outstanding action and neither resumes — and
the sweep only scans pending rows, so nothing finds the run again. The per-run
row lock as the FIRST statement serializes them; the run row rather than an
advisory lock, so COMMIT releases it with no unlock to leak.
"""

from __future__ import annotations

import logging
from uuid import UUID

from django.db import transaction

from cortex.actions.lifecycle import UNSETTLED_STATUSES
from cortex.models import AgentAction, AgentRun

logger = logging.getLogger(__name__)


def lock_run(run_id: UUID) -> None:
    """Serialize settlement for one run. Must be inside a transaction."""
    AgentRun.objects.select_for_update().filter(id=run_id).first()


def unsettled_count(run_id: UUID) -> int:
    """How many of a run's actions are still pending, approved or executing.

    Counted inside the settling transaction so the row just written is included
    — otherwise the count would say the run is still waiting on the thing that
    just finished.
    """
    return AgentAction.objects.filter(agent_run_id=run_id, status__in=UNSETTLED_STATUSES).count()


def resume_if_settled(run_id: UUID) -> bool:
    """Queue the run's continuation once nothing on it is outstanding.

    Asked before enqueueing rather than inside the resume task, so a two-write
    run queues at most one resume instead of a task with nothing to do. Must be
    called inside a transaction; the enqueue is deferred to commit so no worker
    starts before the settlement it is based on is visible.
    """
    from cortex.tasks import get_enqueuer

    lock_run(run_id)
    if unsettled_count(run_id):
        return False
    enqueuer = get_enqueuer()
    transaction.on_commit(lambda: enqueuer.enqueue_resume_run(run_id))
    logger.info("run released for resume", extra={"run_id": str(run_id)})
    return True
