"""POST /api/chat.

The happy path is one assertion; the rejection table is the bulk of it, because
every row of it was a real defect in the Go build and each has an exact status
*and* an exact message the frontend renders verbatim.
"""

from __future__ import annotations

import json
import uuid
from typing import Any

import pytest
from django.db import transaction
from django.test import Client

from cortex.models import AgentRun, Conversation, Message, User
from cortex.tasks import use_enqueuer
from tests.conftest import ExplodingEnqueuer, RecordingEnqueuer

pytestmark = pytest.mark.django_db

JSON = "application/json"


@pytest.fixture(autouse=True)
def _can_start_a_run(stored_key: User, connected_source: User) -> None:
    """Every test here is about the request, not about the gates in front of it.

    The two conflict gates — a missing LLM key, no connected sources — have their
    own module; without both in place every test below would be turned away
    before reaching the behaviour it asserts.
    """


def post(client: Client, body: Any, content_type: str = JSON) -> Any:
    payload = body if isinstance(body, str | bytes) else json.dumps(body)
    return client.post("/api/chat", data=payload, content_type=content_type)


# ---------------------------------------------------------------- happy path --


def test_a_question_is_persisted_and_queued(
    user: User, api_client: Client, recording_enqueuer: RecordingEnqueuer
) -> None:
    response = post(api_client, {"message": "why is ATLAS-145 still open?"})

    assert response.status_code == 202
    body = response.json()
    # Exactly two keys: there is deliberately no `answer`, because a run makes a
    # dozen LLM calls and several upstream round trips — far longer than a
    # request should be held open.
    assert set(body.keys()) == {"conversation_id", "run_id"}

    assert Conversation.objects.count() == 1
    assert Message.objects.count() == 1
    message = Message.objects.get()
    assert message.role == "user"
    assert message.content == "why is ATLAS-145 still open?"

    assert AgentRun.objects.count() == 1
    run = AgentRun.objects.get()
    assert run.status == "pending"
    assert str(run.id) == body["run_id"]
    assert str(run.conversation_id) == body["conversation_id"]


def test_a_second_post_appends_to_the_same_conversation(
    user: User, api_client: Client, recording_enqueuer: RecordingEnqueuer
) -> None:
    first = post(api_client, {"message": "first question"}).json()

    second = post(api_client, {"conversation_id": first["conversation_id"], "message": "follow up"})

    assert second.status_code == 202
    assert second.json()["conversation_id"] == first["conversation_id"]
    assert Conversation.objects.count() == 1
    assert Message.objects.count() == 2
    assert AgentRun.objects.count() == 2


def test_a_new_conversation_is_titled_from_the_message(
    user: User, api_client: Client, recording_enqueuer: RecordingEnqueuer
) -> None:
    post(api_client, {"message": "short question"})

    assert Conversation.objects.get().title == "short question"


def test_a_long_title_is_cut_by_character_and_marked(
    user: User, api_client: Client, recording_enqueuer: RecordingEnqueuer
) -> None:
    """Counted in characters and not bytes, so multi-byte text is not split
    through the middle of a character."""
    message = "é" * 200

    post(api_client, {"message": message})

    title = Conversation.objects.get().title
    assert title is not None
    assert title == "é" * 80 + "…"


# ------------------------------------------------------------------- table --


def test_a_missing_content_type_is_rejected(user: User, api_client: Client) -> None:
    """The content-type check is CSRF defence, not validation. Without it this
    endpoint is a CORS-"simple" request that any page the user visits could POST
    cross-origin with no preflight, spending real money on LLM calls."""
    response = post(api_client, {"message": "hi"}, content_type="application/x-www-form-urlencoded")

    assert response.status_code == 415
    assert response.json() == {"error": "content-type must be application/json"}


def test_a_body_over_the_cap_is_rejected(user: User, api_client: Client) -> None:
    """Read before validation could reject it: without the cap, a single large
    POST is read entirely into memory first."""
    response = post(api_client, {"message": "x" * (64 * 1024 + 100)})

    assert response.status_code == 413
    assert response.json() == {"error": "request body too large"}


def test_an_undecodable_body_is_rejected(user: User, api_client: Client) -> None:
    response = post(api_client, "{not json", content_type=JSON)

    assert response.status_code == 400
    assert response.json() == {"error": "invalid JSON body"}


@pytest.mark.parametrize("message", ["", "   ", "\n\t "])
def test_an_empty_message_is_rejected(user: User, api_client: Client, message: str) -> None:
    response = post(api_client, {"message": message})

    assert response.status_code == 400
    assert response.json() == {"error": "message is required"}


def test_an_absent_message_is_rejected(user: User, api_client: Client) -> None:
    response = post(api_client, {})

    assert response.status_code == 400
    assert response.json() == {"error": "message is required"}


def test_an_oversized_message_is_rejected(user: User, api_client: Client) -> None:
    """Not a one-off cost: the stored message is replayed to the model on every
    later turn of the conversation, and on every iteration of the agent loop."""
    response = post(api_client, {"message": "x" * 8001})

    assert response.status_code == 400
    assert response.json() == {"error": "message must be at most 8000 characters"}


def test_a_message_at_exactly_the_cap_is_accepted(
    user: User, api_client: Client, recording_enqueuer: RecordingEnqueuer
) -> None:
    assert post(api_client, {"message": "x" * 8000}).status_code == 202


def test_an_unparseable_conversation_id_is_rejected(user: User, api_client: Client) -> None:
    response = post(api_client, {"conversation_id": "not-a-uuid", "message": "hi"})

    assert response.status_code == 400
    assert response.json() == {"error": "conversation_id must be a UUID"}


def test_the_zero_conversation_id_is_rejected(user: User, api_client: Client) -> None:
    """The Go version used the zero UUID as its "not supplied" sentinel, so an
    explicit zero UUID in the body parsed to exactly that — indistinguishable
    from an absent field. Instead of 404ing it silently started a brand new
    conversation."""
    response = post(
        api_client,
        {"conversation_id": "00000000-0000-0000-0000-000000000000", "message": "hi"},
    )

    assert response.status_code == 400
    assert response.json() == {"error": "conversation_id must not be the zero UUID"}
    assert Conversation.objects.count() == 0


def test_an_unknown_conversation_is_not_found(user: User, api_client: Client) -> None:
    response = post(api_client, {"conversation_id": str(uuid.uuid4()), "message": "hi"})

    assert response.status_code == 404
    assert response.json() == {"error": "conversation not found"}


def test_another_users_conversation_is_not_found(
    user: User, other_user: User, api_client: Client
) -> None:
    """Ownership is a predicate in the queryset, not a comparison in Python —
    and the same 404 for "does not exist" and "is not yours", so the endpoint
    does not confirm which ids exist."""
    theirs = Conversation.objects.create(user=other_user, title="theirs")

    response = post(api_client, {"conversation_id": str(theirs.id), "message": "hi"})

    assert response.status_code == 404
    assert response.json() == {"error": "conversation not found"}
    assert Message.objects.count() == 0
    assert AgentRun.objects.count() == 0


def test_a_rejected_request_writes_nothing(user: User, api_client: Client) -> None:
    post(api_client, {"message": ""})
    post(api_client, {"message": "x" * 8001})

    assert Conversation.objects.count() == 0
    assert Message.objects.count() == 0
    assert AgentRun.objects.count() == 0


# ------------------------------------------------------------ enqueue timing --


@pytest.mark.django_db(transaction=True)
def test_the_enqueue_happens_after_the_commit(user: User, api_client: Client) -> None:
    """The run row must exist before anything is told to execute it.

    Celery cannot enqueue inside our transaction — the broker is a different
    system — so the call is deferred to commit. Wrapping the request in an outer
    atomic block is what makes the ordering observable: the handler's own
    transaction is then nested, nothing commits until the outer block exits, and
    the enqueue must not have fired before it does.
    """
    enqueuer = RecordingEnqueuer()
    with use_enqueuer(enqueuer):
        with transaction.atomic():
            response = post(api_client, {"message": "hi"})
            assert response.status_code == 202
            assert enqueuer.agent_runs == []

        assert enqueuer.agent_runs == [uuid.UUID(response.json()["run_id"])]


@pytest.mark.django_db(transaction=True)
def test_a_failed_enqueue_still_leaves_the_rows_committed(user: User, api_client: Client) -> None:
    """The documented regression from losing the transactional enqueue.

    The Go build enqueued through the same transaction, so a broker failure
    rolled the message and the run back with it. Under Celery the rows are
    already committed when the enqueue is attempted, so a broker failure leaves
    a `pending` run nothing will ever pick up. Pinned here so it is a known
    state rather than a surprise — the reaper is what recovers it.
    """
    with use_enqueuer(ExplodingEnqueuer()):
        response = post(api_client, {"message": "hi"})

    assert response.status_code == 500
    assert response.json() == {"error": "internal error"}
    assert AgentRun.objects.filter(status="pending").count() == 1
    assert Message.objects.count() == 1
