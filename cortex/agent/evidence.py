"""Evidence rows: the citable sources a run touched.

`evidence.seq` is the citation number the model is shown and cites by — 1..N per
run, in the order the run discovered them. It is stored rather than derived from
row order because the primary key is a UUID and "the third row" is not a stable
concept.
"""

from __future__ import annotations

import logging
import uuid
from uuid import UUID

from django.db import connection

from cortex.tools import EvidenceItem

logger = logging.getLogger(__name__)

# Per-run numbering and per-run dedupe in one statement, which the ORM cannot
# express. The conflict clause is a deliberate no-op UPDATE rather than DO
# NOTHING: the caller needs the existing row's seq back so a second tool call
# surfacing the same document reuses its citation number, and DO NOTHING returns
# no row at all. Assigning tool_call_id to itself keeps "the call that FIRST
# surfaced this" intact.
_INSERT_EVIDENCE = """
INSERT INTO evidence (id, agent_run_id, tool_call_id, seq, source, external_id,
                      title, url, snippet, source_timestamp, created_at)
SELECT %s::uuid, %s::uuid, %s::uuid, coalesce(max(seq), 0) + 1,
       %s::text, %s::text, %s::text, %s::text, %s::text, %s::timestamptz, now()
FROM evidence WHERE agent_run_id = %s::uuid
ON CONFLICT (agent_run_id, source, external_id)
    DO UPDATE SET tool_call_id = evidence.tool_call_id
RETURNING seq
"""


def evidence_key(item: EvidenceItem) -> str:
    """The identity an item is deduplicated by within a run.

    `external_id` is what every tool sets, but the type does not enforce it; the
    URL is the next-best stable identifier and the title a last resort.
    """
    for candidate in (item.external_id, item.url, item.title):
        trimmed = candidate.strip()
        if trimmed:
            return trimmed
    return ""


def insert_evidence(run_id: UUID, tool_call_id: UUID, item: EvidenceItem) -> bool:
    """Store one citable item, assigning this run's next citation number (or
    reusing the number the item already has).

    Returns False when the item was unidentifiable and dropped: such an item
    cannot be deduplicated, so every one would collide on `(run, source, "")` and
    silently overwrite the previous one's tool_call_id.
    """
    external_id = evidence_key(item)
    if not item.source or not external_id:
        return False

    with connection.cursor() as cursor:
        cursor.execute(
            _INSERT_EVIDENCE,
            [
                uuid.uuid4(),
                run_id,
                tool_call_id,
                item.source,
                external_id,
                item.title or None,
                item.url or None,
                item.snippet or None,
                item.timestamp,
                run_id,
            ],
        )
    return True


def record_evidence(
    run_id: UUID, tool_call_id: UUID, tool_name: str, items: tuple[EvidenceItem, ...]
) -> None:
    """Register every item a tool call surfaced, logging the ones it dropped.

    A tool whose evidence is systematically unidentifiable would otherwise lose
    every citation it could have supported in total silence.
    """
    for item in items:
        if not insert_evidence(run_id, tool_call_id, item):
            logger.warning(
                "agent: dropped unidentifiable evidence",
                extra={
                    "run_id": str(run_id),
                    "tool": tool_name,
                    "source": item.source,
                    "title": item.title,
                },
            )
