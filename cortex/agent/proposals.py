"""Proposing a write, and pausing on it.

The loop never performs a write. A write tool returns a proposal; this module
records it, tells the model plainly that nothing has happened, and stops the run.
A separate task performs the write after a human approves, and another resumes
the loop. Nothing in `cortex.agent` can send an email.

That is a structural claim: the orchestrator is handed a `Registry` whose members
can only ever return a `Proposal`, and it never holds a `Writer`. There is no
code path from an agent iteration to an upstream mutation, so no amount of prompt
injection can produce one.
"""

from __future__ import annotations

import json
import logging
import uuid
from dataclasses import dataclass
from datetime import timedelta
from typing import Any
from uuid import UUID

from django.conf import settings
from django.db import connection, transaction
from django.db.models import F, Q
from django.db.models.functions import Coalesce
from django.utils import timezone

from cortex.actions import (
    STATUS_EXECUTED,
    STATUS_EXECUTING,
    STATUS_EXPIRED,
    STATUS_FAILED,
    STATUS_PENDING,
    STATUS_REJECTED,
    idempotency_key,
)
from cortex.agent.events import ACTION_PROPOSED, ActionProposedPayload, append_event
from cortex.models import AgentAction
from cortex.tools import Proposal

logger = logging.getLogger(__name__)

# The agent_runs status of a run that has stopped to wait for a human. Exported
# because it is not only the loop's business: the event stream closes on it, and
# the chat UI renders a paused run differently from a running one.
RUN_STATUS_AWAITING_APPROVAL = "awaiting_approval"

WRITE_LIMIT_REFUSAL = (
    "This account has already performed {count} writes in the last hour, which is the limit "
    "({limit}), so no further write can be proposed right now. Nothing was recorded. Answer the "
    "question with what you have, and say plainly that the write could not be proposed because "
    "the hourly limit was reached."
)

SETTLED_HEADER = (
    "ALREADY DECIDED: this exact request was proposed earlier in this run and is no longer "
    "waiting.\n"
)


@dataclass
class ProposalOutcome:
    """What recording one proposal produced."""

    action_id: UUID | None = None
    # A fresh pending row was created, so the run must stop and wait on it.
    waiting: bool = False
    # No row was created at all — the rate limit, today. It becomes the
    # observation, and the model can act on it.
    refused: str = ""
    # An identical proposal already received a decision. The run was retried, or
    # the model asked again after a resume; pausing again would wait forever for
    # a decision already made.
    settled: str = ""


def record_proposal(
    run_id: UUID,
    owner_id: UUID,
    iteration: int,
    tool_call_id: str,
    tool_name: str,
    proposal: Proposal,
) -> ProposalOutcome:
    """Persist a proposed write and report what the loop should do about it.

    Runs in its own transaction alongside the `action_proposed` event, so the row
    and the event announcing it land together: a row with no event is invisible
    in the run's timeline, and an event with no row points at nothing.
    """
    payload_json = json.dumps(proposal.payload)
    key = idempotency_key(run_id, proposal.action, payload_json)
    out = ProposalOutcome()

    with transaction.atomic():
        refusal = check_write_limit(owner_id)
        if refusal:
            out.refused = refusal
            return out

        action_id = _insert_action(run_id, owner_id, proposal, key)
        if action_id is None:
            # The key collided: this exact write was already proposed for this
            # run, so the existing row — which may already have been decided —
            # must win rather than a second approval being queued for the same
            # thing.
            existing = AgentAction.objects.filter(idempotency_key=key).first()
            if existing is None:
                raise RuntimeError(
                    f"agent: the {proposal.action} proposal vanished after a conflict"
                )
            out.action_id = existing.id
            if existing.status == STATUS_PENDING:
                # Still awaiting a decision. The run waits on it exactly as if it
                # had just been created — which is what happens when a crashed
                # run is retried before anybody decided.
                out.waiting = True
                return out
            out.settled = settled_note(existing)
            return out

        out.action_id = action_id
        out.waiting = True
        append_event(
            run_id,
            ACTION_PROPOSED,
            ActionProposedPayload(
                iteration=iteration,
                action_id=action_id,
                tool_call_id=tool_call_id,
                tool=tool_name,
                source=proposal.source,
                action=proposal.action,
                summary=proposal.summary,
                payload=proposal.payload,
            ),
        )
    return out


def _insert_action(run_id: UUID, owner_id: UUID, proposal: Proposal, key: str) -> UUID | None:
    """Insert the row, or return None when the idempotency key already exists.

    Raw SQL because the ORM cannot express `ON CONFLICT DO NOTHING RETURNING`,
    and knowing whether THIS call created the row is what decides between
    announcing a fresh proposal and reusing a decision already made.
    """
    action_id = uuid.uuid4()
    with connection.cursor() as cursor:
        cursor.execute(
            """
            INSERT INTO agent_actions
                (id, agent_run_id, user_id, source, action, proposed_payload, status,
                 idempotency_key, proposed_at)
            VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s, %s, now())
            ON CONFLICT (idempotency_key) DO NOTHING
            RETURNING id
            """,
            [
                action_id,
                run_id,
                owner_id,
                proposal.source,
                proposal.action,
                json.dumps(proposal.payload),
                STATUS_PENDING,
                key,
            ],
        )
        return action_id if cursor.fetchone() else None


def check_write_limit(owner_id: UUID) -> str:
    """The refusal text when the owner has reached their hourly write ceiling.

    Enforced at proposal time rather than at execution: a limit that fires after
    a person has read a payload and clicked approve has wasted the one expensive
    part of this mechanism — their attention — and told them nothing they could
    have acted on.
    """
    limit = int(settings.WRITES_PER_USER_PER_HOUR)
    if limit <= 0:
        return ""
    since = timezone.now() - timedelta(hours=1)
    # Counted over rows that reached (or are reaching) the upstream system, and
    # windowed on when the write went out rather than when it was proposed: a
    # proposal may sit pending for the whole ACTION_TTL, so counting by
    # proposed_at would let a day's worth of aged approvals all execute inside
    # one minute while counting as zero against the hour.
    count = (
        AgentAction.objects.filter(user_id=owner_id, status__in=(STATUS_EXECUTING, STATUS_EXECUTED))
        .annotate(went_out=Coalesce(F("executed_at"), F("decided_at")))
        .filter(Q(went_out__gt=since))
        .count()
    )
    if count < limit:
        return ""
    return WRITE_LIMIT_REFUSAL.format(count=count, limit=limit)


def settled_note(row: AgentAction) -> str:
    """Tell the model plainly what happened to an identical earlier proposal and,
    in every branch, not to propose it again."""
    if row.status == STATUS_EXECUTED:
        return (
            f"{SETTLED_HEADER}It was approved and carried out. {result_sentence(row.result)}\n"
            "It has therefore already happened once. Do not propose it again."
        )
    if row.status == STATUS_REJECTED:
        reason = (row.reject_reason or "").strip() or "no reason was given"
        return (
            f"{SETTLED_HEADER}A person rejected it, with this reason: {reason}\n"
            "Do not propose it again. Either answer without it, or propose something materially "
            "different that addresses the reason."
        )
    if row.status == STATUS_FAILED:
        detail = (row.error or "").strip() or "no error was recorded"
        return (
            f"{SETTLED_HEADER}It was approved but failed: {detail}\n"
            "Do not retry it automatically — say in your answer that it was attempted and failed, "
            "and what the error was."
        )
    if row.status == STATUS_EXPIRED:
        return (
            f"{SETTLED_HEADER}Nobody decided in time, so it expired and can no longer be carried "
            "out.\nAnswer without it and say that it was never approved."
        )
    return f'{SETTLED_HEADER}Its status is "{row.status}".\nDo not propose it again.'


def result_sentence(raw: Any) -> str:
    """Render an executed action's result for the model, tolerating a result
    column that is absent or not an object."""
    from cortex.agent.resume import untrusted_inline

    if not isinstance(raw, dict):
        return ""
    summary = raw.get("summary")
    if isinstance(summary, str) and summary.strip():
        # Composed by this system, but it quotes the payload's subject line back
        # — which came from whoever wrote the message being replied to.
        return untrusted_inline(summary)
    detail = raw.get("detail")
    fields = detail if isinstance(detail, dict) else raw
    parts = [
        f"{key} {fields[key]}"
        for key in ("issue_key", "message_id", "page_id")
        if isinstance(fields.get(key), str) and fields[key]
    ]
    if not parts:
        return ""
    return "The result was: " + ", ".join(parts) + "."
