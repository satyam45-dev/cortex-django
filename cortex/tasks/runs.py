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

# User-facing and actionable on purpose: the alternative to this text is a
# question that hangs forever behind a spinner.
REAPED_ERROR = "this question was never picked up by a worker — please ask it again"


@shared_task(name=AGENT_RUN_TASK, queue=AGENT_RUN_QUEUE, bind=True, max_retries=3)
def agent_run(self: Any, run_id: str) -> None:
    """Run the agent loop for one run.

    Raising retries, and the orchestrator only raises when it could not *record*
    an outcome — an ordinary failure is already `failed` in `agent_runs`, and a
    retry would spend money to reach the same place. Re-delivery is safe: the
    conditional claim matches zero rows on a run that already finished.
    """
    logger.info("agent run task started", extra={"run_id": run_id, "attempt": self.request.retries})
    # The worker is the one process running on real users' credentials, so it
    # passes the per-user factories: own key, own connected sources.
    run_agent(
        UUID(run_id),
        provider_for_user=provider_for_user,
        registry_for_user=build_registry_builder().for_user,
    )


@shared_task(name=REAP_PENDING_RUNS_TASK, queue=AGENT_RUN_QUEUE)
def reap_pending_runs() -> int:
    """Fail runs that were committed but never queued.

    Exists because the enqueue is not transactional: a death between COMMIT and
    the broker call leaves a `pending` run nothing will pick up. A conditional
    UPDATE, so a run a worker claims in the same instant matches nothing here.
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
