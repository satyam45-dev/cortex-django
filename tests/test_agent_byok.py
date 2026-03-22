"""Each run is billed to its owner's own key.

The property that matters most here is a negative one: there is no fallback to
the server's provider. A user's missing key must never quietly spend the
operator's money, so the server provider is scripted to answer and every test
asserts it was never asked.
"""

from __future__ import annotations

from uuid import UUID

import pytest

from cortex.agent import LLM_KEY_REQUIRED_REASON, LLMKeyUnavailable, run_agent
from cortex.keys.provider import provider_for_user
from cortex.llm import FakeProvider, Provider, ProviderStep
from cortex.models import AgentRun, Conversation, Message, User
from cortex.tools import Registry

pytestmark = pytest.mark.django_db


def queued_run(owner: User) -> AgentRun:
    question = "why is ATLAS-145 open?"
    conversation = Conversation.objects.create(user=owner, title=question)
    Message.objects.create(conversation=conversation, role="user", content=question)
    return AgentRun.objects.create(
        conversation=conversation, query=question, status="pending", model="gpt-4o"
    )


def answering(text: str = "It is blocked on the vendor.") -> FakeProvider:
    """A draft answer plus the completeness check every answer passes through."""
    return FakeProvider(
        ProviderStep(kind="plain", text=text), ProviderStep(kind="plain", text=text)
    )


# ------------------------------------------------------------ the factory ----


def test_the_owners_key_builds_the_provider(user: User) -> None:
    from cortex.keys.service import build_key_service

    build_key_service().save(user.id, "openai", "sk-live-key-Ab12")

    assert isinstance(provider_for_user(user.id), Provider)


def test_a_user_with_no_key_is_permanently_unavailable(user: User) -> None:
    with pytest.raises(LLMKeyUnavailable):
        provider_for_user(user.id)


def test_a_key_that_no_longer_decrypts_is_permanently_unavailable(user: User) -> None:
    from cortex.models import UserLLMKey

    UserLLMKey.objects.create(
        user=user, provider="openai", key_ciphertext=b"not-a-valid-envelope", key_last4="Ab12"
    )

    with pytest.raises(LLMKeyUnavailable):
        provider_for_user(user.id)


def test_a_provider_with_no_implementation_is_permanently_unavailable(user: User) -> None:
    """The column admits gemini so adding it later is an implementation rather
    than a migration; until it is one, a stored gemini key fails the run."""
    from cortex.keys.cipher import build_cipher
    from cortex.models import UserLLMKey

    UserLLMKey.objects.create(
        user=user,
        provider="gemini",
        key_ciphertext=build_cipher().encrypt("gemini-key"),
        key_last4="key1",
    )

    with pytest.raises(LLMKeyUnavailable):
        provider_for_user(user.id)


# ----------------------------------------------------------------- the run ----


def test_the_owners_provider_answers_the_run(user: User) -> None:
    run = queued_run(user)
    theirs = answering()
    server = answering("the server's own provider answered")

    run_agent(run.id, server, Registry(), provider_for_user=lambda _: theirs)

    run.refresh_from_db()
    assert run.status == "completed"
    assert run.answer == "It is blocked on the vendor."
    # The whole point: the server's provider was never reached.
    assert server.calls == []


def test_a_missing_key_fails_the_run_and_does_not_retry(user: User) -> None:
    run = queued_run(user)
    server = answering("the server's own provider answered")

    def unavailable(_: UUID) -> Provider:
        raise LLMKeyUnavailable("keys: no llm key on file")

    # Returning rather than raising is what tells Celery not to retry: the
    # condition does not heal, and there is no money to re-spend on it.
    run_agent(run.id, server, Registry(), provider_for_user=unavailable)

    run.refresh_from_db()
    assert run.status == "failed"
    assert run.error == LLM_KEY_REQUIRED_REASON
    assert run.finished_at is not None
    assert server.calls == []


def test_a_transient_failure_raises_so_the_task_retries(user: User) -> None:
    run = queued_run(user)
    server = answering()

    def flaky(_: UUID) -> Provider:
        raise RuntimeError("connection already closed")

    with pytest.raises(RuntimeError):
        run_agent(run.id, server, Registry(), provider_for_user=flaky)

    run.refresh_from_db()
    # Left claimed rather than failed: a valid-key run must not be permanently
    # failed with "add your API key" over a database blip.
    assert run.status == "running"
    assert run.error is None
    assert server.calls == []


def test_the_failure_reason_reaches_the_transcript(user: User) -> None:
    run = queued_run(user)

    def unavailable(_: UUID) -> Provider:
        raise LLMKeyUnavailable("keys: no llm key on file")

    run_agent(run.id, answering(), Registry(), provider_for_user=unavailable)

    errors = [event.payload for event in run.events.filter(type="run_failed")]
    assert errors and errors[0]["error"] == LLM_KEY_REQUIRED_REASON


def test_without_a_factory_every_run_uses_the_configured_provider(user: User) -> None:
    """Evals, tests and management commands pass no factory at all."""
    run = queued_run(user)
    server = answering()

    run_agent(run.id, server, Registry())

    run.refresh_from_db()
    assert run.status == "completed"
    assert server.calls != []


def test_a_factory_is_never_a_reason_to_skip_configuration() -> None:
    from cortex.agent.orchestrator import Orchestrator

    with pytest.raises(ValueError, match="provider"):
        Orchestrator(registry=Registry())
    with pytest.raises(ValueError, match="registry"):
        Orchestrator(provider=answering())
