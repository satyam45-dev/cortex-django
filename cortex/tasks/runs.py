"""The Celery tasks that drive agent runs."""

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
    """Run the agent loop for one run."""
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
    """Fail runs that were committed but never queued."""
    cutoff = timezone.now() - settings.PENDING_RUN_TIMEOUT
    reaped = AgentRun.objects.filter(status="pending", created_at__lt=cutoff).update(
        status="failed",
        error=REAPED_ERROR,
        finished_at=timezone.now(),
    )
    if reaped:
        logger.warning("reaped pending runs never picked up by a worker", extra={"count": reaped})
    return reaped
