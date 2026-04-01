"""The lifecycle of a proposed write: statuses, legal transitions, the key that
makes a proposal deduplicable, and the registry resolving an action to its writer.

A leaf module on purpose: the agent loop proposes, the HTTP handlers decide and a
task executes — three places that must agree exactly on what "approved" means,
without importing each other.

The invariant the module protects: a write happens at most once, and only after
a human said so. Both halves are enforced by the same mechanism — every
transition is a conditional UPDATE guarded on the expected current status, so
the database decides who wins a race.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from hashlib import sha256
from uuid import UUID

from cortex.tools import canonical_json
from cortex.tools.write import Writer

# The one-way lifecycle:
#   pending -> approved -> executing -> executed | failed
#   pending -> rejected | expired
STATUS_PENDING = "pending"
STATUS_APPROVED = "approved"
STATUS_REJECTED = "rejected"
STATUS_EXECUTING = "executing"
STATUS_EXECUTED = "executed"
STATUS_FAILED = "failed"
STATUS_EXPIRED = "expired"

# Statuses that still block a paused run from resuming: undecided, or decided
# and still in flight.
UNSETTLED_STATUSES = (STATUS_PENDING, STATUS_APPROVED, STATUS_EXECUTING)

# There is no path back. A failed write is not returned to `approved` for another
# attempt — a timeout on a send is not proof no mail went out, and re-sending on
# that guess is worse than reporting the failure.
TRANSITIONS: dict[str, tuple[str, ...]] = {
    STATUS_PENDING: (STATUS_APPROVED, STATUS_REJECTED, STATUS_EXPIRED),
    STATUS_APPROVED: (STATUS_EXECUTING,),
    STATUS_EXECUTING: (STATUS_EXECUTED, STATUS_FAILED),
    STATUS_REJECTED: (),
    STATUS_EXECUTED: (),
    STATUS_FAILED: (),
    STATUS_EXPIRED: (),
}

# Shared because expiry happens in two places — the periodic sweep and the
# approve endpoint refusing a stale row — and the agent's transcript should not
# be able to tell them apart.
EXPIRED_OBSERVATION = (
    "expired: nobody approved or rejected it within the time limit, so it was never carried out"
)


def can_transition(frm: str, to: str) -> bool:
    """Whether `frm -> to` is a legal move. The conditional UPDATEs are the
    enforcement; this table is the specification they implement."""
    return to in TRANSITIONS.get(frm, ())


def terminal(status: str) -> bool:
    """Whether a status can never change again."""
    return status in TRANSITIONS and not TRANSITIONS[status]


def idempotency_key(run_id: UUID, action: str, payload: str) -> str:
    """The unique key for a proposal, derived from its content.

    A retried run re-proposing the same write collides with the original instead
    of queueing a second approval — with a random key a diligent human approving
    both would send two copies. The run id is part of it on purpose: the same
    email proposed by a genuinely later run is a different intent.
    """
    material = f"{run_id}|{action}|{canonical_json(payload)}"
    return sha256(material.encode()).hexdigest()


def payload_key(run_id: UUID, action: str, payload: dict[str, object]) -> str:
    """`idempotency_key` for a payload still in object form."""
    return idempotency_key(run_id, action, json.dumps(payload))


def expired(proposed_at: datetime, ttl: timedelta, now: datetime) -> bool:
    """Whether a proposal has passed its time limit. A ttl of zero or less
    disables expiry."""
    if ttl <= timedelta(0):
        return False
    return now - proposed_at >= ttl


def cutoff(ttl: timedelta, now: datetime) -> datetime:
    """The oldest `proposed_at` a pending action may have and still be decidable.

    Passed to the approve query so the TTL check and the status check are one
    predicate: checked in a separate SELECT, a row could expire in the window
    between the check and the write.
    """
    if ttl <= timedelta(0):
        return datetime.min.replace(tzinfo=now.tzinfo)
    return now - ttl


class ActionRegistry:
    """Resolves an approved action name to the `Writer` that performs it.

    Built per user at execution time: a `Writer` holds that user's credentials,
    so it cannot be shared or cached across users.
    """

    def __init__(self, *writers: Writer) -> None:
        """Duplicate action names are a wiring mistake that would silently
        shadow one capability with another, so they fail here."""
        self._by_action: dict[str, Writer] = {}
        for writer in writers:
            action = writer.action()
            if not action:
                raise ValueError("actions: a writer has an empty action name")
            if action in self._by_action:
                raise ValueError(f"actions: duplicate writer for action {action!r}")
            self._by_action[action] = writer

    def get(self, action: str) -> Writer | None:
        """The writer for an action name, or None — an unknown name is a failed
        action, not a crash: tool names outlive deployments."""
        return self._by_action.get(action)

    def names(self) -> list[str]:
        return sorted(self._by_action)

    def __len__(self) -> int:
        return len(self._by_action)
