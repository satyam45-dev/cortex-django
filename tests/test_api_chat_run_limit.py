"""The per-user run ceiling on POST /api/chat.

The LLM spend is the user's own key, but every run also consumes the server's
Jira, Notion and Gmail quotas.
"""

from __future__ import annotations

import json
from datetime import timedelta
from typing import Any

import pytest
from django.test import Client
from django.utils import timezone

from cortex.models import AgentRun, Conversation, Message, User
from tests.conftest import RecordingEnqueuer

pytestmark = pytest.mark.django_db

PATH = "/api/chat"
JSON = "application/json"


def ask(client: Client, message: str = "why is ATLAS-1 blocked?") -> Any:
    return client.post(PATH, data=json.dumps({"message": message}), content_type=JSON)


def a_run(user: User, *, minutes_ago: int) -> AgentRun:
    conversation = Conversation.objects.create(user=user, title="earlier")
    run = AgentRun.objects.create(
        conversation=conversation, query="earlier", status="completed", model="gpt-4o"
    )
    AgentRun.objects.filter(id=run.id).update(
        created_at=timezone.now() - timedelta(minutes=minutes_ago)
    )
    return run


def test_the_third_run_in_an_hour_is_refused(
    api_client: Client,
    stored_key: User,
    connected_source: User,
    settings: Any,
    recording_enqueuer: RecordingEnqueuer,
) -> None:
    settings.RUNS_PER_USER_PER_HOUR = 2
    a_run(stored_key, minutes_ago=5)
    a_run(stored_key, minutes_ago=30)

    response = ask(api_client)

    assert response.status_code == 429
    assert response.json() == {"error": "run limit reached (2 per hour) — try again later"}
    # Nothing is created: the check sits inside the same transaction.
    assert AgentRun.objects.count() == 2
    assert Message.objects.count() == 0
    assert recording_enqueuer.agent_runs == []


def test_a_run_61_minutes_old_does_not_count(
    api_client: Client,
    stored_key: User,
    connected_source: User,
    settings: Any,
    recording_enqueuer: RecordingEnqueuer,
) -> None:
    settings.RUNS_PER_USER_PER_HOUR = 2
    a_run(stored_key, minutes_ago=5)
    a_run(stored_key, minutes_ago=61)

    assert ask(api_client).status_code == 202


def test_another_users_runs_do_not_count(
    api_client: Client,
    stored_key: User,
    connected_source: User,
    other_user: User,
    settings: Any,
    recording_enqueuer: RecordingEnqueuer,
) -> None:
    settings.RUNS_PER_USER_PER_HOUR = 1
    a_run(other_user, minutes_ago=1)

    assert ask(api_client).status_code == 202


def test_a_non_positive_limit_disables_the_ceiling(
    api_client: Client,
    stored_key: User,
    connected_source: User,
    settings: Any,
    recording_enqueuer: RecordingEnqueuer,
) -> None:
    settings.RUNS_PER_USER_PER_HOUR = 0
    for _ in range(3):
        a_run(stored_key, minutes_ago=1)

    assert ask(api_client).status_code == 202
