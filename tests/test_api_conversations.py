"""GET /api/conversations and GET /api/conversations/{id}/messages."""

from __future__ import annotations

import uuid
from datetime import timedelta

import pytest
from django.test import Client
from django.utils import timezone

from cortex.models import AgentRun, Conversation, Message, User

pytestmark = pytest.mark.django_db


def a_conversation(owner: User, title: str | None, minutes_ago: int = 0) -> Conversation:
    conversation = Conversation.objects.create(user=owner, title=title)
    # auto_now writes on save, so the ordering column is set explicitly.
    Conversation.objects.filter(id=conversation.id).update(
        updated_at=timezone.now() - timedelta(minutes=minutes_ago)
    )
    return conversation


def test_a_user_with_no_conversations_gets_an_empty_array(user: User, api_client: Client) -> None:
    """An empty list is "no conversations yet"; making the frontend distinguish
    [] from null would be a bug factory."""
    response = api_client.get("/api/conversations")

    assert response.status_code == 200
    assert response.json() == []


def test_conversations_come_back_newest_updated_first(user: User, api_client: Client) -> None:
    oldest = a_conversation(user, "oldest", minutes_ago=30)
    newest = a_conversation(user, None, minutes_ago=1)
    middle = a_conversation(user, "middle", minutes_ago=10)

    body = api_client.get("/api/conversations").json()

    assert [row["id"] for row in body] == [str(newest.id), str(middle.id), str(oldest.id)]
    assert "title" in body[0] and body[0]["title"] is None
    assert set(body[0]) == {"id", "title", "created_at", "updated_at"}


def test_another_users_conversations_are_not_listed(
    user: User, other_user: User, api_client: Client
) -> None:
    a_conversation(other_user, "theirs")

    assert api_client.get("/api/conversations").json() == []


def test_messages_carry_the_run_link_only_on_the_assistant_turn(
    user: User, api_client: Client
) -> None:
    """The link is how a reopened conversation resolves its [n] markers through
    the run's trace, long after the SSE stream is gone."""
    conversation = a_conversation(user, "t")
    run = AgentRun.objects.create(conversation=conversation, query="q", status="completed")
    asked = Message.objects.create(conversation=conversation, role="user", content="why?")
    answered = Message.objects.create(
        conversation=conversation, role="assistant", content="because [1]", agent_run=run
    )

    body = api_client.get(f"/api/conversations/{conversation.id}/messages").json()

    assert [row["id"] for row in body] == [str(asked.id), str(answered.id)]
    assert "agent_run_id" in body[0] and body[0]["agent_run_id"] is None
    assert body[1]["agent_run_id"] == str(run.id)
    assert set(body[0]) == {"id", "role", "content", "agent_run_id", "created_at"}


def test_a_conversation_with_no_messages_is_an_empty_array(user: User, api_client: Client) -> None:
    conversation = a_conversation(user, "t")

    assert api_client.get(f"/api/conversations/{conversation.id}/messages").json() == []


def test_another_users_conversation_is_not_found(
    user: User, other_user: User, api_client: Client
) -> None:
    conversation = a_conversation(other_user, "theirs")

    response = api_client.get(f"/api/conversations/{conversation.id}/messages")

    assert response.status_code == 404
    assert response.json() == {"error": "conversation not found"}


def test_an_unknown_conversation_is_not_found(user: User, api_client: Client) -> None:
    response = api_client.get(f"/api/conversations/{uuid.uuid4()}/messages")

    assert response.status_code == 404
    assert response.json() == {"error": "conversation not found"}


def test_a_bad_uuid_is_a_bad_request(user: User, api_client: Client) -> None:
    response = api_client.get("/api/conversations/not-a-uuid/messages")

    assert response.status_code == 400
    assert response.json() == {"error": "conversation id must be a UUID"}
