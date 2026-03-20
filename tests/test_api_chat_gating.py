"""The two gates POST /api/chat puts in front of a run.

Both bodies are load-bearing strings rather than prose: the client routes on
`llm_key_required` to Settings and on `no_sources_connected` to Connections, so
a reworded message does not produce a worse error — it produces a client that
navigates nowhere. Both gates run before anything is created.
"""

from __future__ import annotations

import json

import pytest
from django.test import Client

from cortex.models import AgentRun, Conversation, Message, User

pytestmark = pytest.mark.django_db

JSON = "application/json"


def ask(client: Client) -> object:
    return client.post("/api/chat", data=json.dumps({"message": "hello"}), content_type=JSON)


def nothing_was_created() -> bool:
    return not (
        Conversation.objects.exists() or Message.objects.exists() or AgentRun.objects.exists()
    )


def test_a_keyless_user_is_routed_rather_than_confused(api_client: Client, user: User) -> None:
    response = ask(api_client)

    assert response.status_code == 409
    assert response.json() == {"error": "llm_key_required"}
    assert nothing_was_created()


def test_a_user_with_a_key_gets_past_the_key_gate(
    api_client: Client, stored_key: User, recording_enqueuer: object
) -> None:
    assert ask(api_client).status_code == 202


def test_the_key_gate_is_per_user(api_client: Client, other_user: User, user: User) -> None:
    """Somebody else's key is not this caller's."""
    from cortex.models import UserLLMKey

    UserLLMKey.objects.create(
        user=other_user, provider="openai", key_ciphertext=b"x", key_last4="Ab12"
    )

    assert ask(api_client).status_code == 409
    assert nothing_was_created()
