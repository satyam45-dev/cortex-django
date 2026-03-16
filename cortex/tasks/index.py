"""The Celery task that crawls one source into the vector store.

Ports `internal/jobs/index.go`. As thin as the agent-run task: everything
interesting is in `cortex.rag.indexer`, which knows nothing about Celery and can
therefore be tested with a fake source and a counting embedder.
"""

from __future__ import annotations

import logging
from typing import Any

from celery import shared_task
from django.utils import timezone

from cortex.models import IndexJob
from cortex.rag.factory import build_indexer
from cortex.rag.indexer import UnknownSourceError
from cortex.tasks.names import INDEX_SOURCE_QUEUE, INDEX_SOURCE_TASK

logger = logging.getLogger(__name__)


@shared_task(name=INDEX_SOURCE_TASK, queue=INDEX_SOURCE_QUEUE, bind=True, max_retries=5)
def index_source(self: Any, source: str) -> None:
    """Reindex one source.

    Raising tells Celery to retry, and here that is the right default: unlike an
    agent run, a failed crawl has usually hit a rate limit or a transient
    upstream.

    Be precise about what the retry costs, because the content-hash check is easy
    to over-claim: it makes a retry free only for documents already **written**,
    and `index_source` embeds the whole changed set before it writes any of it —
    so a failure during fetch or embedding has written nothing and the retry
    re-embeds from scratch. What genuinely bounds the damage is
    `INDEX_MAX_DOCUMENTS`.
    """
    logger.info("index job started", extra={"source": source, "attempt": self.request.retries})
    indexer = build_indexer()
    if indexer is None:
        logger.error("index job skipped: no sources configured", extra={"source": source})
        return

    try:
        stats = indexer.index_source(source)
    except UnknownSourceError:
        # The name will be just as unknown next time, so this is not retried —
        # otherwise the task spends its whole budget re-deriving the same answer.
        logger.exception("index job cancelled: unknown source", extra={"source": source})
        return

    record_finished(source)
    logger.info(
        "index job finished",
        extra={
            "source": stats.source,
            "fetched": stats.fetched,
            "changed": stats.changed,
            "unchanged": stats.unchanged,
            "chunks": stats.chunks,
        },
    )


def record_finished(source: str) -> None:
    """Stamp the durable marker the refresh cooldown reads.

    River exposed `river_job` for "when did the last crawl finalize?"; Celery has
    no equivalent, so the task keeps its own row.
    """
    IndexJob.objects.update_or_create(source=source, defaults={"finished_at": timezone.now()})
