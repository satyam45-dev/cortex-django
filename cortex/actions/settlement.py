"""Deciding, in one place, whether a settled action releases its run.

Every path that settles an action asks the same question in the same
transaction: is anything on this run still outstanding? Under READ COMMITTED
that question is unsafe when two actions on one run settle concurrently — each
transaction sees its own settlement plus the OTHER row in its pre-commit state,
so both count one outstanding action and **neither** enqueues a resume. The run
then sits in `awaiting_approval` forever, and the expiry sweep only looks at
pending rows, so nothing would ever find it again.

Taking the per-run row lock as the FIRST statement of each settling transaction
makes those transactions run one at a time per run. The run row rather than an
advisory lock, so COMMIT releases it with no separate unlock to leak.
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

    Asked here, before enqueueing, rather than at the start of the resume task:
    a run that proposed two writes gets a decision on each, and enqueueing after
    the first would queue a task whose only job is to discover it has nothing to
    do. Asking first means at most one resume is ever queued per pause.

    Must be called inside a transaction; the enqueue is deferred to commit so a
    worker cannot start before the settlement it is based on is visible.
    """
    from cortex.tasks import get_enqueuer

    lock_run(run_id)
    if unsettled_count(run_id):
        return False
    enqueuer = get_enqueuer()
    transaction.on_commit(lambda: enqueuer.enqueue_resume_run(run_id))
    logger.info("run released for resume", extra={"run_id": str(run_id)})
    return True
