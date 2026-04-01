"""Releasing a paused run, exactly once, when its last action settles.

Driven against real Postgres with real threads: the hazard this guards against
is a READ COMMITTED one, and it is invisible to a fake.
"""

from __future__ import annotations

import threading
from typing import Any
from uuid import UUID, uuid4

import pytest
from django.db import connection, transaction

from cortex.actions import store as action_store
from cortex.actions.settlement import resume_if_settled, unsettled_count
from cortex.models import AgentAction, AgentRun, Conversation, User
from cortex.tasks import use_enqueuer
from tests.conftest import RecordingEnqueuer

pytestmark = pytest.mark.django_db


def a_run(user: User) -> AgentRun:
    conversation = Conversation.objects.create(user=user, title="q")
    return AgentRun.objects.create(
        conversation=conversation, query="q", status="awaiting_approval", model="gpt-4o"
    )


def an_action(user: User, run: AgentRun, **fields: Any) -> AgentAction:
    return AgentAction.objects.create(
        agent_run=run,
        user=user,
        source="gmail",
        action="gmail.send",
        proposed_payload={"to": ["a@y.test"]},
        idempotency_key=uuid4().hex,
        **fields,
    )


@pytest.mark.parametrize("status", ["pending", "approved", "executing"])
def test_a_run_is_not_released_while_anything_is_outstanding(
    user: User, status: str, recording_enqueuer: RecordingEnqueuer
) -> None:
    run = a_run(user)
    an_action(user, run, status=status)

    with transaction.atomic():
        assert resume_if_settled(run.id) is False
    assert recording_enqueuer.resume_runs == []


def test_the_count_includes_the_row_just_settled(user: User) -> None:
    """Counted inside the settling transaction, or it would say the run is still
    waiting on the thing that just finished."""
    run = a_run(user)
    action = an_action(user, run, status="pending")

    with transaction.atomic():
        action_store.reject(action.id, user.id, "no")
        assert unsettled_count(run.id) == 0


@pytest.mark.django_db(transaction=True)
def test_two_concurrent_settlements_enqueue_exactly_one_resume(user: User) -> None:
    """Under READ COMMITTED each transaction would see its own settlement plus
    the OTHER row in its pre-commit state, so both would count one outstanding
    action and NEITHER would release the run. The per-run row lock is what makes
    them run one at a time; this test fails without it."""
    run = a_run(user)
    first = an_action(user, run, status="pending")
    second = an_action(user, run, status="pending")

    enqueuer = RecordingEnqueuer()
    both_rejected = threading.Barrier(2, timeout=10)
    errors: list[BaseException] = []

    def settle(action_id: UUID) -> None:
        # The enqueuer override is installed once around both threads, not per
        # thread: it is process-wide, and restoring it from the first thread
        # while the second is still running would send that one at the broker.
        try:
            with transaction.atomic():
                action_store.reject(action_id, user.id, "no")
                # Both rejections are written before either asks the question,
                # which is exactly the interleaving that strands the run.
                both_rejected.wait()
                resume_if_settled(run.id)
        except BaseException as exc:
            errors.append(exc)
        finally:
            connection.close()

    threads = [threading.Thread(target=settle, args=(row.id,)) for row in (first, second)]
    with use_enqueuer(enqueuer):
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=15)

    assert errors == []
    assert enqueuer.resume_runs == [run.id]
    assert AgentAction.objects.filter(agent_run=run, status="rejected").count() == 2
