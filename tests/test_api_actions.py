"""GET /api/actions and the two decision endpoints.

The properties under test are the ones a mistake here would cost: ownership is a
predicate in the query rather than a check in Python, a foreign row is
indistinguishable from a missing one, the machine credential cannot decide
anything, and approving queues a task rather than performing the write.
"""

from __future__ import annotations

import json
from datetime import timedelta
from typing import Any
from uuid import uuid4

import pytest
from django.test import Client
from django.utils import timezone

from cortex.agent.events import ACTION_DECIDED, ACTION_FAILED
from cortex.models import AgentAction, AgentRun, Conversation, RunEvent, User
from tests.conftest import RecordingEnqueuer

pytestmark = pytest.mark.django_db

JSON = "application/json"
PATH = "/api/actions"


def a_run(user: User, status: str = "awaiting_approval") -> AgentRun:
    conversation = Conversation.objects.create(user=user, title="q")
    return AgentRun.objects.create(
        conversation=conversation, query="q", status=status, model="gpt-4o"
    )


def an_action(user: User, run: AgentRun | None = None, **fields: Any) -> AgentAction:
    fields.setdefault("proposed_payload", {"to": ["a@y.test"], "subject": "Hi"})
    fields.setdefault("idempotency_key", uuid4().hex)
    return AgentAction.objects.create(
        agent_run=run or a_run(user),
        user=user,
        source="gmail",
        action="gmail.send",
        **fields,
    )


def approve(client: Client, action: AgentAction, body: str | None = None) -> Any:
    if body is None:
        return post_bare(client, f"{PATH}/{action.id}/approve")
    return client.post(f"{PATH}/{action.id}/approve", data=body, content_type=JSON)


def post_bare(client: Client, path: str) -> Any:
    """A POST with no body and no content type — what "approve exactly what was
    proposed" looks like on the wire."""
    return client.generic("POST", path, data=b"", content_type="")


def reject(client: Client, action: AgentAction, reason: str) -> Any:
    return client.post(
        f"{PATH}/{action.id}/reject", data=json.dumps({"reason": reason}), content_type=JSON
    )


def bearer(client: Client, settings: Any) -> dict[str, str]:
    settings.AUTH_API_TOKEN = "operator-token"
    return {"HTTP_AUTHORIZATION": "Bearer operator-token"}


# ------------------------------------------------------------ the listing --


def test_the_listing_is_a_wrapper_object_newest_first(api_client: Client, user: User) -> None:
    older = an_action(user)
    AgentAction.objects.filter(id=older.id).update(proposed_at=timezone.now() - timedelta(hours=2))
    newer = an_action(user)

    response = api_client.get(PATH)

    assert response.status_code == 200
    body = response.json()
    assert [row["id"] for row in body["actions"]] == [str(newer.id), str(older.id)]


def test_the_listing_shows_only_the_callers_own_actions(
    api_client: Client, user: User, other_user: User
) -> None:
    mine = an_action(user)
    an_action(other_user)

    body = api_client.get(PATH).json()
    assert [row["id"] for row in body["actions"]] == [str(mine.id)]


def test_unset_optional_fields_are_omitted_not_null(api_client: Client, user: User) -> None:
    an_action(user)
    row = api_client.get(PATH).json()["actions"][0]

    assert set(row) == {
        "id",
        "agent_run_id",
        "source",
        "action",
        "status",
        "proposed_payload",
        "proposed_at",
        "edited",
        "editable",
    }
    assert row["edited"] is False
    assert row["editable"] is True


def test_an_executed_action_carries_both_payloads_and_its_result(
    api_client: Client, user: User
) -> None:
    an_action(
        user,
        status="executed",
        final_payload={"to": ["a@y.test"], "subject": "Edited"},
        result={"summary": "the email was sent", "detail": {"message_id": "19a"}},
        decided_at=timezone.now(),
        executed_at=timezone.now(),
        decided_by=user,
    )
    row = api_client.get(PATH).json()["actions"][0]

    assert row["proposed_payload"] == {"to": ["a@y.test"], "subject": "Hi"}
    assert row["final_payload"] == {"to": ["a@y.test"], "subject": "Edited"}
    assert row["result"]["detail"]["message_id"] == "19a"
    assert row["edited"] is True
    assert row["editable"] is False


def test_a_pending_action_past_the_ttl_is_not_editable(
    api_client: Client, user: User, settings: Any
) -> None:
    settings.ACTION_TTL = timedelta(hours=24)
    action = an_action(user)
    AgentAction.objects.filter(id=action.id).update(
        proposed_at=timezone.now() - timedelta(hours=25)
    )
    assert api_client.get(PATH).json()["actions"][0]["editable"] is False


@pytest.mark.parametrize("raw", ["0", "-1", "banana"])
def test_a_bad_limit_is_a_400(api_client: Client, raw: str) -> None:
    response = api_client.get(f"{PATH}?limit={raw}")
    assert response.status_code == 400
    assert response.json() == {"error": "limit must be a positive integer"}


def test_the_limit_is_capped(api_client: Client, user: User) -> None:
    for _ in range(3):
        an_action(user)
    assert len(api_client.get(f"{PATH}?limit=500").json()["actions"]) == 3


# ------------------------------------------------------------- approving --


@pytest.mark.django_db(transaction=True)
def test_approving_records_the_decision_and_queues_the_write(
    api_client: Client, user: User, recording_enqueuer: RecordingEnqueuer
) -> None:
    action = an_action(user)

    response = approve(api_client, action)

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "approved"
    assert body["edited"] is False
    assert body["decided_by"] == str(user.id)

    action.refresh_from_db()
    assert action.status == "approved"
    assert action.final_payload == action.proposed_payload
    # The write is queued, not performed inline: a double-clicked request cannot
    # send twice.
    assert recording_enqueuer.execute_writes == [action.id]

    decided = RunEvent.objects.get(agent_run=action.agent_run, type=ACTION_DECIDED).payload
    assert decided["status"] == "approved"
    assert decided["edited"] is False


def test_an_empty_body_with_no_content_type_approves_what_was_proposed(
    api_client: Client, user: User, recording_enqueuer: RecordingEnqueuer
) -> None:
    """Requiring the client to echo the payload back is how a payload gets
    subtly changed by a round trip through a JSON serialiser."""
    action = an_action(user)
    response = post_bare(api_client, f"{PATH}/{action.id}/approve")
    assert response.status_code == 200
    assert response.json()["edited"] is False


def test_an_edited_payload_is_recorded_as_edited(
    api_client: Client, user: User, recording_enqueuer: RecordingEnqueuer
) -> None:
    action = an_action(user)
    edited = {"to": ["a@y.test"], "subject": "Hi", "body": "one more sentence"}

    body = approve(api_client, action, json.dumps({"final_payload": edited})).json()

    assert body["edited"] is True
    assert body["final_payload"] == edited
    decided = RunEvent.objects.get(agent_run=action.agent_run, type=ACTION_DECIDED).payload
    assert decided["edited"] is True


@pytest.mark.django_db(transaction=True)
def test_the_operator_token_cannot_approve(
    client: Client, user: User, settings: Any, recording_enqueuer: RecordingEnqueuer
) -> None:
    """Being admin is not the point; being a person is. A token holder could
    otherwise enable writes, drive a proposal onto the queue and approve it with
    an arbitrary payload, all recorded as the operator's own decision."""
    action = an_action(user)
    response = client.post(
        f"{PATH}/{action.id}/approve", data="{}", content_type=JSON, **bearer(client, settings)
    )

    assert response.status_code == 403
    assert "signed-in person" in response.json()["error"]
    action.refresh_from_db()
    assert action.status == "pending"
    assert recording_enqueuer.execute_writes == []


def test_another_users_action_is_indistinguishable_from_a_missing_one(
    api_client: Client, other_user: User
) -> None:
    theirs = an_action(other_user)
    missing = post_bare(api_client, f"{PATH}/{uuid4()}/approve")
    foreign = approve(api_client, theirs)

    assert (missing.status_code, missing.json()) == (404, {"error": "no such action"})
    assert (foreign.status_code, foreign.json()) == (404, {"error": "no such action"})


@pytest.mark.django_db(transaction=True)
def test_a_second_approval_is_a_conflict_naming_the_status(
    api_client: Client, user: User, recording_enqueuer: RecordingEnqueuer
) -> None:
    """The compare-and-set is the whole idempotency story: the second matches no
    row."""
    action = an_action(user)
    assert approve(api_client, action).status_code == 200

    response = approve(api_client, action)
    assert response.status_code == 409
    assert response.json() == {"error": "this request has already been decided (approved)"}
    assert recording_enqueuer.execute_writes == [action.id]


@pytest.mark.django_db(transaction=True)
def test_an_expired_action_is_refused_marked_expired_and_its_run_released(
    api_client: Client, user: User, settings: Any, recording_enqueuer: RecordingEnqueuer
) -> None:
    """A row left pending is one a clock skew or a widened TTL could find
    decidable again, and a row expired without releasing its run would park that
    investigation forever."""
    settings.ACTION_TTL = timedelta(hours=24)
    run = a_run(user)
    action = an_action(user, run)
    AgentAction.objects.filter(id=action.id).update(
        proposed_at=timezone.now() - timedelta(hours=25)
    )

    response = approve(api_client, action)

    assert response.status_code == 409
    assert response.json()["error"].startswith("this request expired before it was decided")
    action.refresh_from_db()
    assert action.status == "expired"
    assert RunEvent.objects.filter(agent_run=run, type=ACTION_FAILED).exists()
    assert recording_enqueuer.resume_runs == [run.id]
    assert recording_enqueuer.execute_writes == []


def test_a_non_object_final_payload_is_a_400(api_client: Client, user: User) -> None:
    action = an_action(user)
    response = approve(api_client, action, json.dumps({"final_payload": 42}))

    assert response.status_code == 400
    assert response.json() == {"error": "final_payload must be a JSON object"}
    action.refresh_from_db()
    assert action.status == "pending"


def test_a_form_content_type_is_a_415(api_client: Client, user: User) -> None:
    action = an_action(user)
    response = api_client.post(
        f"{PATH}/{action.id}/approve",
        data="final_payload=1",
        content_type="application/x-www-form-urlencoded",
    )
    assert response.status_code == 415
    assert response.json() == {"error": "expected application/json"}


def test_a_bad_uuid_is_a_400(api_client: Client) -> None:
    response = post_bare(api_client, f"{PATH}/not-a-uuid/approve")
    assert response.status_code == 400
    assert response.json() == {"error": "action id must be a uuid"}


# ------------------------------------------------------------- rejecting --


@pytest.mark.parametrize("reason", ["", "   "])
def test_a_blank_reason_is_refused(api_client: Client, user: User, reason: str) -> None:
    """The reason is the only thing the agent has to work with: told "rejected"
    it can do nothing but stop."""
    action = an_action(user)
    response = reject(api_client, action, reason)

    assert response.status_code == 400
    assert response.json() == {
        "error": "reason is required — the agent is told why, so it can answer without this action"
    }
    action.refresh_from_db()
    assert action.status == "pending"


@pytest.mark.django_db(transaction=True)
def test_rejecting_records_the_reason_and_releases_the_run(
    api_client: Client, user: User, recording_enqueuer: RecordingEnqueuer
) -> None:
    run = a_run(user)
    action = an_action(user, run)

    response = reject(api_client, action, "we already emailed them yesterday")

    assert response.status_code == 200
    assert response.json()["reject_reason"] == "we already emailed them yesterday"
    decided = RunEvent.objects.get(agent_run=run, type=ACTION_DECIDED).payload
    assert decided["reason"] == "we already emailed them yesterday"
    assert decided["status"] == "rejected"
    # Exactly one resume, because nothing else on the run is outstanding.
    assert recording_enqueuer.resume_runs == [run.id]


@pytest.mark.django_db(transaction=True)
def test_rejecting_one_of_two_proposals_does_not_release_the_run(
    api_client: Client, user: User, recording_enqueuer: RecordingEnqueuer
) -> None:
    run = a_run(user)
    first = an_action(user, run)
    an_action(user, run)

    assert reject(api_client, first, "not this one").status_code == 200
    assert recording_enqueuer.resume_runs == []


def test_the_operator_token_cannot_reject(client: Client, user: User, settings: Any) -> None:
    action = an_action(user)
    response = client.post(
        f"{PATH}/{action.id}/reject",
        data=json.dumps({"reason": "no"}),
        content_type=JSON,
        **bearer(client, settings),
    )
    assert response.status_code == 403
    assert "signed-in person" in response.json()["error"]


def test_rejecting_requires_a_json_content_type(api_client: Client, user: User) -> None:
    action = an_action(user)
    response = api_client.post(
        f"{PATH}/{action.id}/reject",
        data="reason=no",
        content_type="application/x-www-form-urlencoded",
    )
    assert response.status_code == 415


def test_rejecting_another_users_action_404s(api_client: Client, other_user: User) -> None:
    response = reject(api_client, an_action(other_user), "no")
    assert response.status_code == 404
    assert response.json() == {"error": "no such action"}
