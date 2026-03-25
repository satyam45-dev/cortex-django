"""The approval endpoints: the human half of the write gate.

Three handlers, and between them they are the only way a write ever happens.
Two properties are load-bearing:

* **Ownership is a predicate in the queryset**, not a check in Python. Every one
  of these takes a caller-supplied UUID, and an `agent_actions` row is permission
  to send mail from somebody's account; a forgotten Python-side check would be an
  access-control hole with a very direct consequence.
* **Approving does not perform the write.** It records the decision and queues a
  task, inside one transaction. A handler that sent the email inline would send a
  second one on every retried or double-clicked request, and there would be
  nothing to compare-and-set against.

The audit list is read-only by design. An executed write cannot be undone from
here or anywhere else — the record of what happened is the recourse, which is
exactly why the record is complete.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any
from uuid import UUID

from django.conf import settings
from django.db import transaction
from django.http import HttpRequest
from django.utils import timezone
from ninja import Schema

from cortex.actions import STATUS_PENDING, cutoff, expired
from cortex.actions import store as action_store
from cortex.actions.settlement import resume_if_settled
from cortex.agent.actionevents import record_action_decided, record_action_failed
from cortex.api.auth import AuthUser, current_user
from cortex.api.body import parse_json_object, read_body
from cortex.api.errors import ApiError, BadRequest, Conflict, NotFound, UnsupportedMediaType
from cortex.api.router import api
from cortex.models import AgentAction
from cortex.tasks import get_enqueuer

logger = logging.getLogger(__name__)

DEFAULT_LIST_LIMIT = 50
MAX_LIST_LIMIT = 200

NO_SUCH_ACTION = "no such action"
OPERATOR_TOKEN_REFUSED = (
    "a write can only be approved or declined by a signed-in person, not with the operator "
    "API token"
)
REASON_REQUIRED = "reason is required — the agent is told why, so it can answer without this action"
EXPIRED_CONFLICT = "this request expired before it was decided, so it can no longer be carried out"


class ActionResponse(Schema):
    """One action as the API reports it, mirroring `AgentAction` in `types.ts`.

    Both payloads are sent in full, and that is the point of the whole feature:
    the approval card renders the proposal field by field, and the audit view
    shows what was proposed beside what was approved so a reader can see whether
    a person changed it.
    """

    id: UUID
    agent_run_id: UUID
    source: str
    action: str
    status: str
    proposed_payload: Any = None
    final_payload: Any = None
    reject_reason: str | None = None
    result: dict[str, Any] | None = None
    error: str | None = None
    proposed_at: datetime
    decided_at: datetime | None = None
    executed_at: datetime | None = None
    decided_by: UUID | None = None
    # Computed, not stored, so the UI never has to diff two JSON documents to
    # answer the question an auditor asks first.
    edited: bool
    # Still pending and not yet expired — the only state in which the approve
    # and reject buttons do anything. Computed here against the same TTL the
    # approve query enforces, instead of the browser guessing from a timestamp.
    editable: bool


class ActionsResponse(Schema):
    """The wrapper object the contract declares; `api.ts` unwraps
    `body.actions ?? []`."""

    actions: list[ActionResponse]


@api.get("/actions", response={200: ActionsResponse}, exclude_none=True, url_name="list_actions")
def list_actions(request: HttpRequest, limit: str | None = None) -> ActionsResponse:
    user = current_user(request)
    rows = AgentAction.objects.filter(user_id=user.id).order_by("-proposed_at")[: _limit(limit)]
    return ActionsResponse(actions=[_response(row) for row in rows])


@api.post(
    "/actions/{action_id}/approve",
    response={200: ActionResponse},
    exclude_none=True,
    url_name="approve_action",
)
def approve_action(request: HttpRequest, action_id: str) -> ActionResponse:
    """Record a human's approval and queue the write.

    The body is optional: omitted means "approve exactly what was proposed",
    which must not require the client to echo the payload back — a round trip
    through a JSON serialiser is how a payload gets subtly changed by accident.
    So a content type is required only when a body was actually sent; every
    other mutating endpoint guards it unconditionally, and the endpoint that
    sends email should not be the exception.
    """
    user = require_human(request)
    if request.headers.get("Content-Type"):
        _require_json(request)
    identifier = _action_id(action_id)

    raw = read_body(request)
    final_payload: Any = None
    if raw.strip():
        body = parse_json_object(raw)
        supplied = body.get("final_payload")
        if supplied is not None:
            # An object specifically, not merely valid JSON: every write payload
            # is an object, and accepting a bare number or string would store
            # something that only fails to decode later — after a person has
            # already approved it, which is the worst possible moment.
            if not isinstance(supplied, dict):
                raise BadRequest("final_payload must be a JSON object")
            final_payload = supplied

    # Read first, scoped by user, so ownership is checked before anything else
    # and a foreign row is indistinguishable from a nonexistent one. Reading then
    # writing is not a race: the approve UPDATE re-checks the status in its own
    # predicate, so a decision landing in between makes this one lose cleanly.
    existing = AgentAction.objects.filter(id=identifier, user_id=user.id).first()
    if existing is None:
        raise NotFound(NO_SUCH_ACTION)
    if final_payload is None:
        final_payload = existing.proposed_payload

    enqueuer = get_enqueuer()
    with transaction.atomic():
        decided = action_store.approve(
            identifier, user.id, final_payload, cutoff(settings.ACTION_TTL, timezone.now())
        )
        if decided is None:
            # Reported outside this transaction: `_undecidable` may need to mark
            # the row expired, and raising from in here would roll that back
            # along with everything else.
            edited = False
        else:
            edited = _edited(decided)
            record_action_decided(
                decided.agent_run_id,
                decided.id,
                decided.action,
                decided.status,
                "",
                user.id,
                decided.decided_at or timezone.now(),
                edited,
            )
            # Deferred to commit because Celery cannot enqueue inside our
            # transaction: the task can never start before the approval is
            # visible, and the opposite window — a commit with no queued task —
            # is what the sweep's orphaned-approval backstop closes.
            transaction.on_commit(lambda: enqueuer.enqueue_execute_write(identifier))

    if decided is None:
        raise _undecidable(identifier, user.id)

    logger.info(
        "action approved",
        extra={"action_id": str(identifier), "run_id": str(decided.agent_run_id), "edited": edited},
    )
    return _response(decided)


@api.post(
    "/actions/{action_id}/reject",
    response={200: ActionResponse},
    exclude_none=True,
    url_name="reject_action",
)
def reject_action(request: HttpRequest, action_id: str) -> ActionResponse:
    """Record a human's rejection, with the reason the agent answers around.

    The reason is not ceremony: it is the only thing the agent has to work with.
    Told "rejected" it can do nothing but stop; told "we already emailed them
    yesterday" it can answer the question properly. So a body is mandatory here,
    and so is its content type.
    """
    user = require_human(request)
    _require_json(request)
    identifier = _action_id(action_id)

    body = parse_json_object(read_body(request))
    raw_reason = body.get("reason")
    reason = raw_reason.strip() if isinstance(raw_reason, str) else ""
    if not reason:
        raise BadRequest(REASON_REQUIRED)

    # Ownership first, so a reject cannot be used to probe for the existence of
    # somebody else's action.
    if not AgentAction.objects.filter(id=identifier, user_id=user.id).exists():
        raise NotFound(NO_SUCH_ACTION)

    with transaction.atomic():
        decided = action_store.reject(identifier, user.id, reason)
        if decided is not None:
            record_action_decided(
                decided.agent_run_id,
                decided.id,
                decided.action,
                decided.status,
                reason,
                user.id,
                decided.decided_at or timezone.now(),
                False,
            )
            # A rejection settles this action, so the run may now continue — but
            # only if nothing else on it is outstanding.
            resume_if_settled(decided.agent_run_id)

    if decided is None:
        raise _undecidable(identifier, user.id)

    logger.info(
        "action rejected",
        extra={"action_id": str(identifier), "run_id": str(decided.agent_run_id)},
    )
    return _response(decided)


def _require_json(request: HttpRequest) -> None:
    """The decision endpoints answer with their own wording; every other
    mutating endpoint shares `cortex.api.body.require_json`."""
    if request.content_type != "application/json":
        raise UnsupportedMediaType("expected application/json")


def require_human(request: HttpRequest) -> AuthUser:
    """Refuse the static operator token on a decision endpoint.

    The one guarantee in the approval design that is NOT configurable is that a
    write happens only after a person read the payload and approved it. The
    bearer token is a shared machine credential — documented for `make index`,
    carried by scripts, present in shell history — and admitting it here would
    let a token holder enable writes, drive a proposal onto the queue and approve
    it with an arbitrary payload, all recorded as the operator's own decision. No
    human would have seen anything. Being admin is not the point; being a person
    is, so this is checked separately from `is_admin`.
    """
    user = current_user(request)
    if user.is_machine:
        logger.warning(
            "refused a write decision made with the operator token",
            extra={"path": request.path},
        )
        raise ApiError(403, OPERATOR_TOKEN_REFUSED)
    return user


def _undecidable(action_id: UUID, user_id: UUID) -> ApiError:
    """Say which of the three reasons a decision matched no row.

    Worth the extra read: "conflict" alone leaves a person staring at a button
    that did nothing, while "somebody already approved this" and "this expired
    yesterday" are different situations with different next steps.
    """
    row = AgentAction.objects.filter(id=action_id, user_id=user_id).first()
    if row is None:
        return NotFound(NO_SUCH_ACTION)
    if row.status != STATUS_PENDING:
        return Conflict(f"this request has already been decided ({row.status})")

    # Still pending, so the status guard was not what refused: the age was. The
    # row is marked expired rather than merely refused, because a row left
    # pending is one that a clock skew, a widened ACTION_TTL or a restart with
    # different config could find decidable again.
    _expire_stale(action_id)
    return Conflict(EXPIRED_CONFLICT)


def _expire_stale(action_id: UUID) -> None:
    """Mark a pending-but-overdue proposal expired and release its run.

    The marking cannot be done on its own: the periodic sweep only looks at
    pending rows, so a row moved to `expired` without its run being released
    would leave that run parked in `awaiting_approval` with nothing left in the
    system able to find it. So this takes the same three steps the sweep takes,
    in one transaction.
    """
    try:
        with transaction.atomic():
            gone = action_store.expire(action_id)
            if gone is None:
                # Decided in the moment between the refusal and this update:
                # somebody else's successful decision, nothing to correct.
                return
            from cortex.actions import EXPIRED_OBSERVATION

            record_action_failed(gone.agent_run_id, gone.id, gone.action, EXPIRED_OBSERVATION)
            resume_if_settled(gone.agent_run_id)
    except Exception:
        # The refusal still stands — the age check already rejected the approval
        # and nothing was queued. Only the bookkeeping failed, so it is logged
        # rather than turned into a 500 suggesting the write might yet happen.
        logger.exception(
            "actions: could not mark a refused approval expired",
            extra={"action_id": str(action_id)},
        )


def _limit(raw: str | None) -> int:
    if raw is None or raw == "":
        return DEFAULT_LIST_LIMIT
    try:
        parsed = int(raw)
    except ValueError as exc:
        raise BadRequest("limit must be a positive integer") from exc
    if parsed <= 0:
        raise BadRequest("limit must be a positive integer")
    return min(parsed, MAX_LIST_LIMIT)


def _action_id(raw: str) -> UUID:
    try:
        return UUID(raw)
    except (AttributeError, TypeError, ValueError) as exc:
        raise BadRequest("action id must be a uuid") from exc


def _edited(row: AgentAction) -> bool:
    from cortex.agent.resume import payload_edited

    return payload_edited(row)


def _response(row: AgentAction) -> ActionResponse:
    return ActionResponse(
        id=row.id,
        agent_run_id=row.agent_run_id,
        source=row.source,
        action=row.action,
        status=row.status,
        proposed_payload=row.proposed_payload,
        final_payload=row.final_payload,
        reject_reason=row.reject_reason or None,
        result=row.result if isinstance(row.result, dict) else None,
        error=row.error or None,
        proposed_at=row.proposed_at,
        decided_at=row.decided_at,
        executed_at=row.executed_at,
        decided_by=row.decided_by_id,
        edited=_edited(row),
        editable=row.status == STATUS_PENDING
        and not expired(row.proposed_at, settings.ACTION_TTL, timezone.now()),
    )
