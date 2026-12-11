"""The approval-gate events written from outside the loop."""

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
    """Append the event for a human's approve or reject."""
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
