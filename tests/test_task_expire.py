"""The hourly expiry sweep and the two liveness backstops.

The sweep is not what makes a stale proposal unexecutable — the approve query
already refuses one in the same predicate as the status. It is what stops a run
that nobody answered sitting in `awaiting_approval` forever.
"""

from __future__ import annotations

from datetime import timedelta
from typing import Any
from uuid import uuid4

import pytest
from django.utils import timezone

from cortex.actions import EXPIRED_OBSERVATION
from cortex.agent.events import ACTION_FAILED
from cortex.models import AgentAction, AgentRun, Conversation, RunEvent, User
from cortex.tasks.expire import expire_actions
from tests.conftest import RecordingEnqueuer

pytestmark = pytest.mark.django_db(transaction=True)


def a_run(user: User, status: str = "awaiting_approval") -> AgentRun:
    conversation = Conversation.objects.create(user=user, title="q")
    return AgentRun.objects.create(
        conversation=conversation, query="q", status=status, model="gpt-4o"
    )


def an_action(user: User, run: AgentRun, *, age: timedelta, **fields: Any) -> AgentAction:
    fields.setdefault("status", "pending")
    action = AgentAction.objects.create(
        agent_run=run,
        user=user,
        source="gmail",
        action="gmail.send",
        proposed_payload={"to": ["a@y.test"]},
        idempotency_key=uuid4().hex,
        **fields,
    )
    AgentAction.objects.filter(id=action.id).update(proposed_at=timezone.now() - age)
    action.refresh_from_db()
    return action


@pytest.fixture(autouse=True)
def _ttl(settings: Any) -> None:
    settings.ACTION_TTL = timedelta(hours=24)
    settings.APPROVED_REENQUEUE_AFTER = timedelta(minutes=5)


def test_an_overdue_proposal_is_expired_and_its_run_released(
    user: User, recording_enqueuer: RecordingEnqueuer
) -> None:
    run = a_run(user)
    action = an_action(user, run, age=timedelta(hours=25))

    assert expire_actions() == 1

    action.refresh_from_db()
    assert action.status == "expired"
    failed = RunEvent.objects.get(agent_run=run, type=ACTION_FAILED).payload
    assert failed["error"] == EXPIRED_OBSERVATION
    assert recording_enqueuer.resume_runs == [run.id]


def test_a_proposal_inside_the_window_is_left_alone(
    user: User, recording_enqueuer: RecordingEnqueuer
) -> None:
    action = an_action(user, a_run(user), age=timedelta(hours=23))

    assert expire_actions() == 0

    action.refresh_from_db()
    assert action.status == "pending"
    assert recording_enqueuer.resume_runs == []


def test_a_run_with_two_expired_proposals_is_resumed_once(
    user: User, recording_enqueuer: RecordingEnqueuer
) -> None:
    """The resumes are enqueued after every row is settled, so the count each
    run is tested against reflects the whole batch."""
    run = a_run(user)
    an_action(user, run, age=timedelta(hours=25))
    an_action(user, run, age=timedelta(hours=26))

    assert expire_actions() == 2
    assert recording_enqueuer.resume_runs == [run.id]


def test_a_run_with_one_expired_and_one_live_proposal_is_not_released(
    user: User, recording_enqueuer: RecordingEnqueuer
) -> None:
    run = a_run(user)
    an_action(user, run, age=timedelta(hours=25))
    an_action(user, run, age=timedelta(hours=1))

    assert expire_actions() == 1
    assert recording_enqueuer.resume_runs == []


def test_expiry_is_disabled_by_a_non_positive_ttl(
    user: User, settings: Any, recording_enqueuer: RecordingEnqueuer
) -> None:
    settings.ACTION_TTL = timedelta(0)
    action = an_action(user, a_run(user), age=timedelta(days=400))

    assert expire_actions() == 0
    action.refresh_from_db()
    assert action.status == "pending"


# ------------------------------------------------------------- backstop 1 --


def test_a_run_stuck_awaiting_approval_with_nothing_outstanding_is_released(
    user: User, recording_enqueuer: RecordingEnqueuer
) -> None:
    """This should never find anything — the per-run lock is what prevents it —
    and it exists because the failure it recovers from is invisible and
    permanent: the person who asked simply never gets an answer."""
    run = a_run(user)
    an_action(user, run, age=timedelta(minutes=1), status="rejected", reject_reason="no")

    expire_actions()

    assert recording_enqueuer.resume_runs == [run.id]


def test_a_run_still_waiting_on_a_decision_is_not_released(
    user: User, recording_enqueuer: RecordingEnqueuer
) -> None:
    run = a_run(user)
    an_action(user, run, age=timedelta(minutes=1))

    expire_actions()

    assert recording_enqueuer.resume_runs == []


def test_a_finished_run_is_never_resumed(user: User, recording_enqueuer: RecordingEnqueuer) -> None:
    run = a_run(user, status="completed")
    an_action(user, run, age=timedelta(minutes=1), status="executed")

    expire_actions()

    assert recording_enqueuer.resume_runs == []


# ------------------------------------------------------------- backstop 2 --


def test_an_approval_nothing_executed_is_re_enqueued(
    user: User, recording_enqueuer: RecordingEnqueuer
) -> None:
    """A process death between COMMIT and the broker call leaves an action
    approved that nothing will execute; re-enqueueing is safe because the
    compare-and-set means a duplicate claims nothing."""
    run = a_run(user)
    action = an_action(user, run, age=timedelta(minutes=10), status="approved")
    AgentAction.objects.filter(id=action.id).update(
        decided_at=timezone.now() - timedelta(minutes=10)
    )

    expire_actions()

    assert recording_enqueuer.execute_writes == [action.id]


def test_a_freshly_approved_action_is_not_re_enqueued(
    user: User, recording_enqueuer: RecordingEnqueuer
) -> None:
    run = a_run(user)
    action = an_action(user, run, age=timedelta(minutes=1), status="approved")
    AgentAction.objects.filter(id=action.id).update(decided_at=timezone.now())

    expire_actions()

    assert recording_enqueuer.execute_writes == []


def test_the_duplicate_enqueue_claims_nothing_once_the_row_moved_on(
    user: User, recording_enqueuer: RecordingEnqueuer
) -> None:
    """The safety of the backstop, asserted rather than asserted about: a row
    that is no longer `approved` is not re-queued at all."""
    run = a_run(user)
    action = an_action(user, run, age=timedelta(minutes=10), status="executing")
    AgentAction.objects.filter(id=action.id).update(
        decided_at=timezone.now() - timedelta(minutes=10)
    )

    expire_actions()

    assert recording_enqueuer.execute_writes == []
