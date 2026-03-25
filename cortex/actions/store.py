"""The conditional UPDATEs that advance an action's lifecycle.

Every transition here is `filter(id=…, status=<expected>).update(…)` returning a
row count — never read-then-write. That compare-and-set is the whole idempotency
story: two concurrent approvals resolve to one because the second matches no
row, and a retried execution task finds the row already claimed and sends
nothing.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID

from django.utils import timezone

from cortex.actions.lifecycle import (
    STATUS_APPROVED,
    STATUS_EXECUTED,
    STATUS_EXECUTING,
    STATUS_EXPIRED,
    STATUS_FAILED,
    STATUS_PENDING,
    STATUS_REJECTED,
)
from cortex.models import AgentAction


def approve(
    action_id: UUID, user_id: UUID, final_payload: Any, cutoff_at: datetime
) -> AgentAction | None:
    """Move a pending action to `approved`, or None when nothing matched.

    Ownership, status and the TTL are ONE predicate. The user filter is belt and
    braces given the handler's pre-read, but "one person cannot decide another
    person's write" belongs in the statement that performs the decision: a
    future caller that forgets the pre-read is then a no-op, not a breach. And
    checking the age in the same predicate as the status means a row cannot
    expire in the gap between them.
    """
    now = timezone.now()
    updated = AgentAction.objects.filter(
        id=action_id, user_id=user_id, status=STATUS_PENDING, proposed_at__gt=cutoff_at
    ).update(
        status=STATUS_APPROVED, final_payload=final_payload, decided_by_id=user_id, decided_at=now
    )
    return AgentAction.objects.filter(id=action_id).first() if updated else None


def reject(action_id: UUID, user_id: UUID, reason: str) -> AgentAction | None:
    """Move a pending action to `rejected`, or None when nothing matched."""
    updated = AgentAction.objects.filter(
        id=action_id, user_id=user_id, status=STATUS_PENDING
    ).update(
        status=STATUS_REJECTED,
        reject_reason=reason,
        decided_by_id=user_id,
        decided_at=timezone.now(),
    )
    return AgentAction.objects.filter(id=action_id).first() if updated else None


def expire(action_id: UUID) -> AgentAction | None:
    """Retire a pending action nobody decided in time."""
    updated = AgentAction.objects.filter(id=action_id, status=STATUS_PENDING).update(
        status=STATUS_EXPIRED, decided_at=timezone.now()
    )
    return AgentAction.objects.filter(id=action_id).first() if updated else None


def begin_executing(action_id: UUID) -> AgentAction | None:
    """Claim an approved action for execution.

    This one line is where the exactly-once property lives: the claim happens
    BEFORE the upstream call, so a retried task finds the row already claimed
    and sends nothing.
    """
    updated = AgentAction.objects.filter(id=action_id, status=STATUS_APPROVED).update(
        status=STATUS_EXECUTING
    )
    return AgentAction.objects.filter(id=action_id).first() if updated else None


def finish(action_id: UUID, result: dict[str, Any]) -> AgentAction | None:
    """Record a write that landed."""
    now = timezone.now()
    updated = AgentAction.objects.filter(id=action_id, status=STATUS_EXECUTING).update(
        status=STATUS_EXECUTED, result=result, executed_at=now
    )
    return AgentAction.objects.filter(id=action_id).first() if updated else None


def fail(action_id: UUID, error: str) -> AgentAction | None:
    """Record a write that was approved and did not happen."""
    now = timezone.now()
    updated = AgentAction.objects.filter(id=action_id, status=STATUS_EXECUTING).update(
        status=STATUS_FAILED, error=error, executed_at=now
    )
    return AgentAction.objects.filter(id=action_id).first() if updated else None
