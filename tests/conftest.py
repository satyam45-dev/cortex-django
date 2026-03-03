"""Shared pytest fixtures.

The fake enqueuers live here rather than in `cortex/` on purpose. `FakeProvider`
is production code because the eval harness and the management commands script a
model with it; nothing outside a test ever wants a queue that refuses to queue,
so these stay on this side of the boundary.
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime
from uuid import UUID

import pytest
from django.test import Client

from cortex.models import User


@pytest.fixture
def dev_user_email() -> str:
    from django.conf import settings

    return str(settings.DEV_USER_EMAIL)


@pytest.fixture
def user(db: None, dev_user_email: str) -> User:
    """The user the handlers resolve to while authentication is hardcoded."""
    return User.objects.create(email=dev_user_email)


@pytest.fixture
def other_user(db: None) -> User:
    """Somebody else — the second user every ownership assertion needs.

    Ownership predicates are invisible until a second user exists: with one
    user, a handler that forgot the owner filter passes every test.
    """
    return User.objects.create(email="someone.else@example.com")


@pytest.fixture
def api_client() -> Client:
    return Client()


class RecordingEnqueuer:
    """An `Enqueuer` that remembers what it was asked to queue."""

    def __init__(self) -> None:
        self.agent_runs: list[UUID] = []
        self.index_sources: list[str] = []
        self.execute_writes: list[UUID] = []
        self.resume_runs: list[UUID] = []

    def enqueue_agent_run(self, run_id: UUID) -> None:
        self.agent_runs.append(run_id)

    def enqueue_index_source(self, source: str) -> None:
        self.index_sources.append(source)

    def enqueue_execute_write(self, action_id: UUID) -> None:
        self.execute_writes.append(action_id)

    def enqueue_resume_run(self, run_id: UUID) -> None:
        self.resume_runs.append(run_id)

    def newest_finalized_index_job(self) -> datetime | None:
        return None


class ExplodingEnqueuer(RecordingEnqueuer):
    """An `Enqueuer` whose broker is unreachable.

    The default for handler tests that are not *about* queueing: a handler that
    quietly queues something the test did not expect should fail loudly, not
    pass.
    """

    def enqueue_agent_run(self, run_id: UUID) -> None:
        raise RuntimeError("broker unreachable")


@pytest.fixture
def recording_enqueuer() -> Iterator[RecordingEnqueuer]:
    from cortex.tasks import use_enqueuer

    enqueuer = RecordingEnqueuer()
    with use_enqueuer(enqueuer):
        yield enqueuer
