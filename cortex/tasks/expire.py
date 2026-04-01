"""The hourly expiry sweep, and the two liveness backstops beside it.

The sweep is **not** what makes an expired proposal unexecutable — the approve
query checks the age in the same predicate as the status, so a stale row cannot
be approved even if this never runs. What it is for is the other half: a run that
proposed a write and was never answered would otherwise sit in
`awaiting_approval` forever, with a pending card in the chat and an
investigation nobody ever got an answer to. So the sweep expires the row AND
resumes the run, telling the agent the proposal was never decided.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from uuid import UUID

from celery import shared_task
from django.conf import settings
from django.db import transaction
from django.utils import timezone

from cortex.actions import EXPIRED_OBSERVATION, STATUS_APPROVED, STATUS_PENDING, cutoff
from cortex.actions import store as action_store
from cortex.actions.settlement import lock_run, unsettled_count
from cortex.agent.actionevents import record_action_failed
from cortex.agent.proposals import RUN_STATUS_AWAITING_APPROVAL
from cortex.models import AgentAction, AgentRun
from cortex.tasks import get_enqueuer
from cortex.tasks.names import EXPIRE_ACTIONS_TASK, WRITE_ACTION_QUEUE

logger = logging.getLogger(__name__)

# Hourly, against a limit measured in hours. Running it every minute would buy
# nothing but wake-ups.
EXPIRE_INTERVAL = timedelta(hours=1)
# A backlog is worked through over successive hours rather than in one
# transaction holding thousands of rows.
EXPIRE_BATCH = 200


@shared_task(name=EXPIRE_ACTIONS_TASK, queue=WRITE_ACTION_QUEUE)
def expire_actions() -> int:
    """Expire one batch of overdue proposals, then run both backstops."""
    ttl = settings.ACTION_TTL
    expired = 0
    released: set[UUID] = set()
    if ttl > timedelta(0):
        expired, released = _expire_batch(cutoff(ttl, timezone.now()))
        if expired:
            logger.info("expired undecided write proposals", extra={"count": expired})

    # Separate transactions, deliberately: each takes per-run locks of its own,
    # and keeping them apart means they cannot interleave their acquisition. The
    # runs the batch just released are skipped — they are still
    # `awaiting_approval` until their resume task actually runs, so the backstop
    # would otherwise queue a second one for every sweep.
    _resume_stalled_runs(released)
    _reenqueue_orphaned_approvals()
    return expired


def _expire_batch(cutoff_at: datetime) -> tuple[int, set[UUID]]:
    """Expire every pending proposal older than the cutoff, and release the runs
    that no longer have anything outstanding."""
    released: set[UUID] = set()
    with transaction.atomic():
        overdue = list(
            AgentAction.objects.filter(status=STATUS_PENDING, proposed_at__lte=cutoff_at).order_by(
                "proposed_at"
            )[:EXPIRE_BATCH]
        )
        if not overdue:
            return 0, released

        # Every affected run is locked up front in a deterministic order. Each
        # settling transaction takes the same per-run lock; this one settles a
        # whole batch, so without a fixed order two overlapping batches could
        # take the same locks in opposite orders and deadlock.
        run_ids = sorted({row.agent_run_id for row in overdue})
        for run_id in run_ids:
            lock_run(run_id)

        touched: set[UUID] = set()
        expired = 0
        for row in overdue:
            gone = action_store.expire(row.id)
            if gone is None:
                # Decided between the list and this update. The person got there
                # first, which is the good outcome.
                continue
            record_action_failed(gone.agent_run_id, gone.id, gone.action, EXPIRED_OBSERVATION)
            expired += 1
            touched.add(gone.agent_run_id)

        # Enqueued after every row is settled, so the unsettled count each run is
        # tested against reflects the whole batch: a run with two expired
        # proposals is resumed once, not twice.
        enqueuer = get_enqueuer()
        for run_id in sorted(touched):
            if unsettled_count(run_id):
                continue
            released.add(run_id)
            transaction.on_commit(
                lambda run_id=run_id: enqueuer.enqueue_resume_run(run_id)  # type: ignore[misc]
            )
    return expired, released


def _resume_stalled_runs(skip: set[UUID]) -> int:
    """Release runs that are paused for a decision already made.

    This should never find anything — the per-run lock each settling transaction
    takes is what prevents it — and it exists because the failure it recovers
    from is invisible and permanent: such a run has no pending action, so the
    expiry sweep cannot see it either, and the person who asked simply never
    gets an answer.
    """
    with transaction.atomic():
        stalled = list(
            AgentRun.objects.filter(status=RUN_STATUS_AWAITING_APPROVAL)
            .exclude(id__in=skip)
            .exclude(actions__status__in=("pending", "approved", "executing"))
            .order_by("id")
            .values_list("id", flat=True)[:EXPIRE_BATCH]
        )
        if not stalled:
            return 0

        enqueuer = get_enqueuer()
        released = 0
        for run_id in stalled:
            lock_run(run_id)
            # Re-checked under the lock: the row was read before it was held, so
            # a settlement could have enqueued the resume in between.
            if unsettled_count(run_id):
                continue
            transaction.on_commit(
                lambda run_id=run_id: enqueuer.enqueue_resume_run(run_id)  # type: ignore[misc]
            )
            released += 1
    if released:
        logger.warning(
            "resumed runs that were paused for a decision already made",
            extra={"count": released},
        )
    return released


def _reenqueue_orphaned_approvals() -> int:
    """Re-queue approvals nothing will ever execute.

    Django-specific, with no Go counterpart: the execution enqueue is
    `transaction.on_commit` rather than transactional, so a process death
    between COMMIT and the broker call leaves an action `approved` that nothing
    will execute. Re-enqueueing is safe precisely because of the compare-and-set
    in the write task: if the original task did run, the row is no longer
    `approved` and the duplicate claims nothing. Like `foundation`'s pending-run
    reaper, this disappears when the queue becomes transactional.
    """
    stale = timezone.now() - settings.APPROVED_REENQUEUE_AFTER
    orphaned = list(
        AgentAction.objects.filter(status=STATUS_APPROVED, decided_at__lt=stale)
        .order_by("decided_at")
        .values_list("id", flat=True)[:EXPIRE_BATCH]
    )
    if not orphaned:
        return 0
    enqueuer = get_enqueuer()
    for action_id in orphaned:
        enqueuer.enqueue_execute_write(action_id)
    logger.warning(
        "re-enqueued approved writes that were never executed", extra={"count": len(orphaned)}
    )
    return len(orphaned)
