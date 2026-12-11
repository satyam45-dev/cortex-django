"""Deciding, in one place, whether a settled action releases its run."""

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
    """How many of a run's actions are still pending, approved or executing."""
    return AgentAction.objects.filter(agent_run_id=run_id, status__in=UNSETTLED_STATUSES).count()


def resume_if_settled(run_id: UUID) -> bool:
    """Queue the run's continuation once nothing on it is outstanding."""
    from cortex.tasks import get_enqueuer

    lock_run(run_id)
    if unsettled_count(run_id):
        return False
    enqueuer = get_enqueuer()
    transaction.on_commit(lambda: enqueuer.enqueue_resume_run(run_id))
    logger.info("run released for resume", extra={"run_id": str(run_id)})
    return True
