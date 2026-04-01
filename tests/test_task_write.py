"""The execute_write task: the only code that can cause a side effect upstream.

The exactly-once property is one line — the compare-and-set that claims the row
happens BEFORE the upstream call — so the assertions here count requests on the
mock transport rather than trusting a status column.
"""

from __future__ import annotations

import json
from typing import Any
from uuid import UUID, uuid4

import httpx
import pytest

from cortex.actions import ActionRegistry
from cortex.agent.events import ACTION_EXECUTED, ACTION_FAILED
from cortex.models import AgentAction, AgentRun, Conversation, RunEvent, User
from cortex.tasks.writes import INTERRUPTED, execute_write, use_writers
from cortex.tools.gmail import GmailClient
from cortex.tools.gmail.writers import new_writers as gmail_writers
from cortex.tools.gmail.writetools import WriteConfig
from tests.conftest import RecordingEnqueuer
from tests.test_write_tools import GMAIL_BASE, StaticTokens

pytestmark = pytest.mark.django_db

SEND_PATH = "/gmail/v1/users/me/messages/send"
PAYLOAD = {"from": "me@x.test", "to": ["a@y.test"], "subject": "Hi", "body": "There"}


class Mailbox:
    """A Gmail that counts sends. A test that actually sent an email would be a
    failed test; a test that sent twice is the bug this whole feature prevents."""

    def __init__(self, status: int = 200) -> None:
        self.status = status
        self.sends = 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path != SEND_PATH:
            return httpx.Response(404, json={})
        self.sends += 1
        if self.status != 200:
            return httpx.Response(self.status, json={"error": {"message": "refused"}})
        return httpx.Response(200, json={"id": "19a", "threadId": "t1"})


def registry_for(mailbox: Mailbox) -> ActionRegistry:
    client = GmailClient(
        token_source=StaticTokens(),
        allow_unscoped=True,
        base_url=GMAIL_BASE,
        http_client=httpx.Client(transport=httpx.MockTransport(mailbox)),
        min_interval=-1.0,
        max_retries=0,
    )
    return ActionRegistry(*gmail_writers(client, WriteConfig(sender="me@x.test")))


def a_run(user: User) -> AgentRun:
    conversation = Conversation.objects.create(user=user, title="q")
    return AgentRun.objects.create(
        conversation=conversation, query="q", status="awaiting_approval", model="gpt-4o"
    )


def an_action(user: User, run: AgentRun, **fields: Any) -> AgentAction:
    fields.setdefault("status", "approved")
    fields.setdefault("final_payload", PAYLOAD)
    return AgentAction.objects.create(
        agent_run=run,
        user=user,
        source="gmail",
        action="gmail.send",
        proposed_payload=PAYLOAD,
        idempotency_key=uuid4().hex,
        **fields,
    )


def run_task(action: AgentAction, retries: int = 0) -> None:
    """Call the task body the way Celery would, with the attempt number it would
    carry."""
    execute_write.push_request(retries=retries)
    try:
        execute_write.run(str(action.id))
    finally:
        execute_write.pop_request()


# ------------------------------------------------------------ exactly once --


@pytest.mark.django_db(transaction=True)
def test_a_task_run_twice_performs_the_write_once(
    user: User, recording_enqueuer: RecordingEnqueuer
) -> None:
    run = a_run(user)
    action = an_action(user, run)
    mailbox = Mailbox()

    with use_writers(lambda _user_id: registry_for(mailbox)):
        run_task(action)
        # A redelivered message: the row is no longer `approved`, so the claim
        # matches nothing and nothing is sent.
        run_task(action)

    assert mailbox.sends == 1
    action.refresh_from_db()
    assert action.status == "executed"
    assert action.result["detail"]["message_id"] == "19a"
    assert action.executed_at is not None

    executed = RunEvent.objects.get(agent_run=run, type=ACTION_EXECUTED).payload
    assert executed["summary"].startswith("the email was sent to a@y.test")
    assert recording_enqueuer.resume_runs == [run.id]


@pytest.mark.django_db(transaction=True)
def test_an_attempt_that_died_mid_send_is_never_re_sent(
    user: User, recording_enqueuer: RecordingEnqueuer
) -> None:
    """Whether the write reached the upstream system is genuinely unknown, and
    retrying a write that may already have landed is worse than reporting the
    uncertainty."""
    run = a_run(user)
    action = an_action(user, run, status="executing")
    mailbox = Mailbox()

    with use_writers(lambda _user_id: registry_for(mailbox)):
        run_task(action, retries=1)

    assert mailbox.sends == 0
    action.refresh_from_db()
    assert action.status == "failed"
    assert action.error == INTERRUPTED
    assert "interrupted while being carried out" in action.error
    assert RunEvent.objects.filter(agent_run=run, type=ACTION_FAILED).exists()
    assert recording_enqueuer.resume_runs == [run.id]


def test_a_first_attempt_finding_the_row_executing_sends_nothing_and_waits(user: User) -> None:
    """Without the retry as evidence, an `executing` row belongs to somebody
    else's in-flight attempt."""
    run = a_run(user)
    action = an_action(user, run, status="executing")
    mailbox = Mailbox()

    with use_writers(lambda _user_id: registry_for(mailbox)):
        run_task(action, retries=0)

    assert mailbox.sends == 0
    action.refresh_from_db()
    assert action.status == "executing"


@pytest.mark.parametrize("status", ["pending", "rejected", "expired", "executed", "failed"])
def test_a_row_that_is_not_awaiting_execution_sends_nothing(user: User, status: str) -> None:
    action = an_action(user, a_run(user), status=status)
    mailbox = Mailbox()

    with use_writers(lambda _user_id: registry_for(mailbox)):
        run_task(action)

    assert mailbox.sends == 0
    action.refresh_from_db()
    assert action.status == status


def test_an_action_that_no_longer_exists_is_a_no_op(user: User) -> None:
    mailbox = Mailbox()
    missing = AgentAction(id=uuid4())
    with use_writers(lambda _user_id: registry_for(mailbox)):
        run_task(missing)
    assert mailbox.sends == 0


# ------------------------------------------------------- revoked capability --


@pytest.mark.django_db(transaction=True)
def test_writes_switched_off_after_approval_fail_the_action_and_send_nothing(
    user: User, recording_enqueuer: RecordingEnqueuer
) -> None:
    """Revoking permission has to mean revoking it: the executor is simply not
    there."""
    run = a_run(user)
    action = an_action(user, run)

    with use_writers(lambda _user_id: ActionRegistry()):
        run_task(action)

    action.refresh_from_db()
    assert action.status == "failed"
    assert action.error is not None
    assert 'can no longer perform "gmail.send"' in action.error
    assert recording_enqueuer.resume_runs == [run.id]


# -------------------------------------------------------- upstream failure --


@pytest.mark.django_db(transaction=True)
def test_an_upstream_error_fails_the_row_without_failing_the_task(
    user: User, recording_enqueuer: RecordingEnqueuer
) -> None:
    """Retrying an upstream failure would risk sending something twice to fix a
    problem a person needs to see."""
    run = a_run(user)
    action = an_action(user, run)
    mailbox = Mailbox(status=400)

    with use_writers(lambda _user_id: registry_for(mailbox)):
        run_task(action)

    action.refresh_from_db()
    assert action.status == "failed"
    assert action.error
    failed = RunEvent.objects.get(agent_run=run, type=ACTION_FAILED).payload
    assert failed["action"] == "gmail.send"
    assert recording_enqueuer.resume_runs == [run.id]


# -------------------------------------------------------- resolve before claim --


def test_a_failing_writer_factory_leaves_the_row_approved(user: User) -> None:
    """Claiming first would leave the row `executing` with nothing sent, and the
    retry would then read that as a crash mid-send: an approval spent and a
    misleading audit record for a write that provably never left."""
    action = an_action(user, a_run(user))
    attempts: list[int] = []
    mailbox = Mailbox()

    def factory(_user_id: UUID) -> ActionRegistry:
        attempts.append(1)
        if len(attempts) == 1:
            raise RuntimeError("connection pool saturated")
        return registry_for(mailbox)

    with use_writers(factory):
        with pytest.raises(RuntimeError, match="saturated"):
            run_task(action)
        action.refresh_from_db()
        assert action.status == "approved"
        assert mailbox.sends == 0

        # The retry re-claims cleanly and the approval survives.
        run_task(action, retries=1)

    action.refresh_from_db()
    assert action.status == "executed"
    assert mailbox.sends == 1


# ------------------------------------------------------------ the payload --


def test_the_approved_payload_is_what_goes_out(user: User) -> None:
    action = an_action(
        user,
        a_run(user),
        final_payload={**PAYLOAD, "subject": "Edited by a person"},
    )
    mailbox = Mailbox()

    with use_writers(lambda _user_id: registry_for(mailbox)):
        run_task(action)

    action.refresh_from_db()
    assert action.result["detail"]["subject"] == "Edited by a person"


def test_the_proposal_is_the_fallback_when_no_final_payload_was_stored(user: User) -> None:
    """Belt and braces: the proposal is the only other thing anybody ever saw."""
    action = an_action(user, a_run(user), final_payload=None)
    mailbox = Mailbox()

    with use_writers(lambda _user_id: registry_for(mailbox)):
        run_task(action)

    action.refresh_from_db()
    assert action.status == "executed"
    assert json.loads(json.dumps(action.result))["detail"]["subject"] == "Hi"
