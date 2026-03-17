"""The enqueue side of the job system.

Ports the `Enqueuer` interface in `internal/api/api.go` together with
`internal/jobs/client.go`. The indirection earns its keep twice: it keeps the
API layer independent of the queue implementation, and it lets a handler test
drive the failure path with a fake that simply raises.

**The Go/Django divergence, stated honestly.** The Go `Enqueuer` methods take a
`pgx.Tx`, because River writes its job row through *our* transaction: the
message, the `agent_runs` row and the queued job commit together or not at all.
Celery cannot do that — the broker is a different system. So the signatures here
take no transaction, and every call site wraps the call in
`transaction.on_commit(...)`. That narrows the window; it does not close it. A
process death between COMMIT and the broker call leaves a `pending` run no
worker will ever pick up, which is precisely what the pending-run reaper exists
to contain. Moving to Procrastinate later deletes both the window and the
reaper.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Protocol
from uuid import UUID

from cortex.tasks.names import (
    AGENT_RUN_QUEUE,
    AGENT_RUN_TASK,
    EXECUTE_WRITE_TASK,
    INDEX_SOURCE_QUEUE,
    INDEX_SOURCE_TASK,
    RESUME_RUN_TASK,
    WRITE_ACTION_QUEUE,
)

logger = logging.getLogger(__name__)


class Enqueuer(Protocol):
    """Everything the API layer is allowed to know about the queue."""

    def enqueue_agent_run(self, run_id: UUID) -> None: ...

    def enqueue_index_source(self, source: str) -> None: ...

    def enqueue_execute_write(self, action_id: UUID) -> None: ...

    def enqueue_resume_run(self, run_id: UUID) -> None: ...

    def newest_finalized_index_job(self) -> datetime | None: ...


class CeleryEnqueuer:
    """The only implementation that touches Celery.

    Every method dispatches by task *name* through `send_task` rather than by
    importing the task function. That is deliberate: importing a task module
    here would drag the orchestrator, the provider and the tool registry into
    the import graph of anything that merely wants to queue work — including the
    API process, which never executes a task.
    """

    def enqueue_agent_run(self, run_id: UUID) -> None:
        self._send(AGENT_RUN_TASK, AGENT_RUN_QUEUE, str(run_id))

    def enqueue_index_source(self, source: str) -> None:
        self._send(INDEX_SOURCE_TASK, INDEX_SOURCE_QUEUE, source)

    def enqueue_execute_write(self, action_id: UUID) -> None:
        self._send(EXECUTE_WRITE_TASK, WRITE_ACTION_QUEUE, str(action_id))

    def enqueue_resume_run(self, run_id: UUID) -> None:
        # Shares the agent-run queue rather than claiming its own: a resume *is*
        # an agent run, and giving it separate concurrency would let a burst of
        # approvals drive more loops at once than the iteration budget assumes.
        self._send(RESUME_RUN_TASK, AGENT_RUN_QUEUE, str(run_id))

    def newest_finalized_index_job(self) -> datetime | None:
        """When the most recent indexing crawl last finalized.

        River exposed its own `river_job` table for this; Celery has no
        equivalent, so the marker is a row the `index_source` task writes itself.
        """
        from cortex.models import IndexJob

        return (
            IndexJob.objects.filter(finished_at__isnull=False)
            .order_by("-finished_at")
            .values_list("finished_at", flat=True)
            .first()
        )

    @staticmethod
    def _send(task: str, queue: str, *args: object) -> None:
        from celery import current_app

        current_app.send_task(task, args=list(args), queue=queue)
        logger.info("task enqueued", extra={"task": task, "queue": queue})
