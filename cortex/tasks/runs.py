"""The Celery tasks that drive agent runs.

Ports `internal/jobs/worker.go`. Both tasks are intentionally almost empty: all
the interesting behaviour lives in `cortex.agent.orchestrator`, which knows
nothing about Celery, so the loop can be tested with a scripted provider and no
broker. A task that contained logic would drag Celery into every one of those
tests.
"""

from __future__ import annotations

import logging
from typing import Any
from uuid import UUID

from celery import shared_task
from django.conf import settings
from django.utils import timezone

from cortex.agent import run_agent
from cortex.connections.registry import build_registry_builder
from cortex.keys.provider import provider_for_user
from cortex.models import AgentRun
from cortex.tasks.names import AGENT_RUN_QUEUE, AGENT_RUN_TASK, REAP_PENDING_RUNS_TASK

logger = logging.getLogger(__name__)

# The text a reaped run carries. Deliberately user-facing and actionable: the
# failure this contains is a question that would otherwise hang forever, and a
# visible error a person can act on is strictly better than a spinner.
REAPED_ERROR = "this question was never picked up by a worker — please ask it again"


@shared_task(name=AGENT_RUN_TASK, queue=AGENT_RUN_QUEUE, bind=True, max_retries=3)
def agent_run(self: Any, run_id: str) -> None:
    """Run the agent loop for one run.

    Raising tells Celery to retry. The orchestrator only does that when it could
    not *record* an outcome — an ordinary failure is already written to
    `agent_runs` as `failed` and returns normally, because a retry would spend
    money again to reach the same place.

    Re-delivery is safe because the orchestrator claims its run with a
    conditional UPDATE: a second attempt on a run that already finished matches
    zero rows and returns.
    """
    logger.info("agent run task started", extra={"run_id": run_id, "attempt": self.request.retries})
    # The worker is the one process that runs on real users' credentials, so it
    # is the one that passes the per-user factories: every run is billed to its
    # owner's own key and answers from their own connected sources.
    run_agent(
        UUID(run_id),
        provider_for_user=provider_for_user,
        registry_for_user=build_registry_builder().for_user,
    )


@shared_task(name=REAP_PENDING_RUNS_TASK, queue=AGENT_RUN_QUEUE)
def reap_pending_runs() -> int:
    """Fail runs that were committed but never queued.

    This task has no counterpart in the Go build, and it exists solely because
    Celery lost the transactional enqueue: the broker is a different system from
    the database, so the enqueue is a second write and a process death between
    COMMIT and that write leaves a `pending` run nothing will ever pick up.

    A conditional UPDATE rather than a read-then-write, for the same reason the
    claim is: a run that a worker picks up in the same instant this sweep runs
    is already `running` and matches nothing here.
    """
    cutoff = timezone.now() - settings.PENDING_RUN_TIMEOUT
    reaped = AgentRun.objects.filter(status="pending", created_at__lt=cutoff).update(
        status="failed",
        error=REAPED_ERROR,
        finished_at=timezone.now(),
    )
    if reaped:
        logger.warning("reaped pending runs never picked up by a worker", extra={"count": reaped})
    return reaped
