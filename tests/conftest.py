"""Shared pytest fixtures.

The fake enqueuers live here rather than in `cortex/` on purpose. `FakeProvider`
is production code because the eval harness and the management commands script a
model with it; nothing outside a test ever wants a queue that refuses to queue,
so these stay on this side of the boundary.
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime
from importlib import import_module
from uuid import UUID

import pytest
from django.test import Client

from cortex.auth import SESSION_USER_KEY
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


def sign_in(client: Client, user: User) -> Client:
    """Give a test client a session cookie for `user`.

    Built through the configured session engine rather than by calling the login
    endpoint, so a handler test never depends on a round trip to Google.
    """
    from django.conf import settings

    engine = import_module(str(settings.SESSION_ENGINE))
    session = engine.SessionStore()
    session[SESSION_USER_KEY] = str(user.id)
    session.save()
    client.cookies[str(settings.SESSION_COOKIE_NAME)] = session.session_key or ""
    return client


@pytest.fixture
def anonymous_client() -> Client:
    """A client carrying no credential at all."""
    return Client()


@pytest.fixture
def api_client(user: User) -> Client:
    """Signed in as the dev user, which is what every handler test assumes."""
    return sign_in(Client(), user)


@pytest.fixture
def other_client(other_user: User) -> Client:
    """Signed in as somebody else — the second identity every ownership
    assertion needs."""
    return sign_in(Client(), other_user)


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
        """The real query, not a stub: this is a database read rather than a
        broker call, and the refresh cooldown is asserted through it."""
        from cortex.models import IndexJob

        return (
            IndexJob.objects.filter(finished_at__isnull=False)
            .order_by("-finished_at")
            .values_list("finished_at", flat=True)
            .first()
        )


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


@pytest.fixture
def stored_key(user: User) -> User:
    """A user with an LLM key on file — the first thing POST /api/chat checks."""
    from cortex.models import UserLLMKey

    UserLLMKey.objects.create(
        user=user, provider="openai", key_ciphertext=b"ciphertext", key_last4="Ab12"
    )
    return user


@pytest.fixture
def connected_source(user: User) -> User:
    """A user with one source of their own connected — the second thing
    POST /api/chat checks, and what puts their account in user mode."""
    from cortex.models import UserConnection

    UserConnection.objects.create(
        user=user, source="jira", credentials_ciphertext=b"ciphertext", identity={}
    )
    return user
