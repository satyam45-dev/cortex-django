"""The approval-gate events written from outside the loop.

A decision is made by an HTTP handler and a write is performed by a task, but
both belong in the RUN's timeline — the trace panel shows one story, and a pause
with no visible decision is a hole in it. So the payload shapes stay owned by the
agent package, which is also the package that replays them, and these three
functions are the way in.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID

from cortex.agent.events import (
    ACTION_DECIDED,
    ACTION_EXECUTED,
    ACTION_FAILED,
    ActionDecidedPayload,
    ActionExecutedPayload,
    ActionFailedPayload,
    append_event,
)


def record_action_decided(
    run_id: UUID,
    action_id: UUID,
    action: str,
    status: str,
    reason: str,
    decided_by: UUID | None,
    decided_at: datetime,
    edited: bool,
) -> None:
    """Append the event for a human's approve or reject.

    `edited` is computed by the caller, which has both payloads in hand, and
    stored rather than derived later so the audit answer to "did a person change
    this?" survives even if the payloads are ever compacted.
    """
    append_event(
        run_id,
        ACTION_DECIDED,
        ActionDecidedPayload(
            action_id=action_id,
            action=action,
            status=status,
            reason=reason or None,
            decided_by=decided_by,
            decided_at=decided_at,
            edited=edited,
        ),
    )


def record_action_executed(
    run_id: UUID, action_id: UUID, action: str, summary: str, result: dict[str, Any] | None
) -> None:
    """Append the event for a write that landed."""
    append_event(
        run_id,
        ACTION_EXECUTED,
        ActionExecutedPayload(
            action_id=action_id, action=action, summary=summary, result=result or None
        ),
    )


def record_action_failed(run_id: UUID, action_id: UUID, action: str, error: str) -> None:
    """Append the event for a write that was approved and did not happen."""
    append_event(
        run_id,
        ACTION_FAILED,
        ActionFailedPayload(action_id=action_id, action=action, error=error),
    )
