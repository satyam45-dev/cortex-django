"""GET /api/runs/{id} — the polling half of the async chat flow.

The serialization assertions are written as `"answer" in body and body["answer"]
is None`, deliberately. `response.json() == {...}` would pass on an omitted key
in some comparisons and `== ""` is a different bug with the same look; the
client distinguishes a run still working from one that finished with nothing to
say, and both of those mistakes erase that distinction.
"""

from __future__ import annotations

import uuid

import pytest
from django.test import Client
from django.utils import timezone

from cortex.models import AgentRun, Conversation, User

pytestmark = pytest.mark.django_db


def make_run(owner: User, **fields: object) -> AgentRun:
    conversation = Conversation.objects.create(user=owner, title="t")
    defaults: dict[str, object] = {"query": "q", "status": "pending", "model": "gpt-4o"}
    defaults.update(fields)
    return AgentRun.objects.create(conversation=conversation, **defaults)


def test_a_pending_run_sends_null_and_not_an_omitted_key(user: User, api_client: Client) -> None:
    run = make_run(user)

    response = api_client.get(f"/api/runs/{run.id}")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "pending"
    assert "answer" in body and body["answer"] is None
    assert "error" in body and body["error"] is None
    assert "latency_ms" in body and body["latency_ms"] is None
    assert "input_tokens" in body and body["input_tokens"] is None
    assert "output_tokens" in body and body["output_tokens"] is None
    assert body["model"] == "gpt-4o"
    assert body["run_id"] == str(run.id)
    assert body["conversation_id"] == str(run.conversation_id)


def test_the_body_carries_exactly_the_contract_keys(user: User, api_client: Client) -> None:
    run = make_run(user)

    body = api_client.get(f"/api/runs/{run.id}").json()

    assert set(body.keys()) == {
        "run_id",
        "conversation_id",
        "status",
        "answer",
        "error",
        "model",
        "latency_ms",
        "input_tokens",
        "output_tokens",
    }


def test_a_completed_run_carries_its_answer_and_totals(user: User, api_client: Client) -> None:
    run = make_run(
        user,
        status="completed",
        answer="ATLAS-145 is blocked on the vendor.",
        latency_ms=812,
        input_tokens=21,
        output_tokens=9,
        finished_at=timezone.now(),
    )

    body = api_client.get(f"/api/runs/{run.id}").json()

    assert body["status"] == "completed"
    assert body["answer"] == "ATLAS-145 is blocked on the vendor."
    assert body["error"] is None
    assert body["latency_ms"] == 812
    assert body["input_tokens"] == 21
    assert body["output_tokens"] == 9


def test_a_failed_run_carries_its_error(user: User, api_client: Client) -> None:
    run = make_run(user, status="failed", error="llm request timed out")

    body = api_client.get(f"/api/runs/{run.id}").json()

    assert body["status"] == "failed"
    assert body["answer"] is None
    assert body["error"] == "llm request timed out"


@pytest.mark.parametrize("bad", ["not-a-uuid", "123", "00000000-0000-0000-0000"])
def test_a_bad_run_id_is_a_bad_request(user: User, api_client: Client, bad: str) -> None:
    response = api_client.get(f"/api/runs/{bad}")

    assert response.status_code == 400
    assert response.json() == {"error": "run id must be a UUID"}


def test_an_unknown_run_is_not_found(user: User, api_client: Client) -> None:
    response = api_client.get(f"/api/runs/{uuid.uuid4()}")

    assert response.status_code == 404
    assert response.json() == {"error": "run not found"}


def test_another_users_run_is_not_found(user: User, other_user: User, api_client: Client) -> None:
    """Ownership is enforced in the query, not in Python: the run id comes
    straight from the caller, and joining through conversations is what stops
    this being an IDOR the moment a second user exists. The answer is the same
    as for a nonexistent id, so the endpoint does not confirm which ids exist.
    """
    theirs = make_run(other_user, status="completed", answer="their private answer")

    response = api_client.get(f"/api/runs/{theirs.id}")

    assert response.status_code == 404
    assert response.json() == {"error": "run not found"}
    assert "their private answer" not in response.content.decode()
