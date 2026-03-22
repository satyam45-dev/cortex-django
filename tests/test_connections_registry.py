"""The per-run tool registry, built from one user's connections.

The rule under test is demo all-or-nothing: any connection of their own and the
run sees only those sources — no demo clients, and no knowledge base, because
the indexed corpus IS the demo workspace and it must never leak into an answer
about somebody's real data.
"""

from __future__ import annotations

from collections.abc import Iterator
from uuid import UUID, uuid4

import pytest
import respx
from django.test.utils import override_settings

from cortex.agent import NO_USABLE_SOURCES_REASON, NoUsableSources, run_agent
from cortex.agent.prompt import Sources
from cortex.auth import oidc as oidc_module
from cortex.connections import (
    ConnectionService,
    GmailCredentials,
    JiraCredentials,
    NotionCredentials,
)
from cortex.connections.registry import NoSourcesConnected, RegistryBuilder
from cortex.keys.cipher import build_cipher
from cortex.llm import FakeProvider, ProviderStep
from cortex.models import AgentRun, Conversation, Message, User, UserConnection
from cortex.tools import Registry
from tests import fakegoogle as google

pytestmark = pytest.mark.django_db

SITE = "https://demo.atlassian.net"
JIRA = JiraCredentials(base_url=SITE, email="a@b.test", api_token="jira-token")
KNOWLEDGE_BASE = "search_knowledge_base"

settings_for_google = override_settings(
    GOOGLE_OAUTH_CLIENT_ID=google.CLIENT_ID,
    GOOGLE_OAUTH_CLIENT_SECRET=google.CLIENT_SECRET,
)


@pytest.fixture
def service() -> ConnectionService:
    return ConnectionService(build_cipher(), ["gmail", "jira", "notion"])


@pytest.fixture
def demo() -> Registry:
    """A stand-in for the real demo registry: the assertions are about WHICH
    registry comes back, not about what the demo workspace holds."""
    from tests.stubtools import StubTool

    return Registry(StubTool(name=KNOWLEDGE_BASE))


@pytest.fixture
def builder(service: ConnectionService, demo: Registry) -> RegistryBuilder:
    return RegistryBuilder(service, demo)


@pytest.fixture(autouse=True)
def _fake_google(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(oidc_module, "GOOGLE_TOKEN_URL", google.TOKEN_URL)
    with settings_for_google:
        yield


def status_of(service: ConnectionService, user: User, source: str) -> str:
    return next(info.status for info in service.list(user.id) if info.source == source)


# -------------------------------------------------------------- demo mode ----


def test_zero_connections_plus_the_toggle_gets_the_whole_demo_workspace(
    builder: RegistryBuilder, service: ConnectionService, demo: Registry, user: User
) -> None:
    service.set_use_demo(user.id, True)

    registry, sources = builder.for_user(user.id)

    # The same instance, so the demo registry's per-upstream pacing is shared.
    assert registry is demo
    assert sources == Sources(mode="demo", connected=())


def test_zero_connections_without_the_toggle_never_starts_a_run(
    builder: RegistryBuilder, user: User
) -> None:
    with pytest.raises(NoSourcesConnected):
        builder.for_user(user.id)


def test_the_toggle_on_a_deployment_with_no_demo_says_so(
    service: ConnectionService, user: User
) -> None:
    """Rather than answering from an empty registry, which would produce a
    confident answer drawn from nothing."""
    service.set_use_demo(user.id, True)

    with pytest.raises(NoSourcesConnected, match="no demo workspace"):
        RegistryBuilder(service, None).for_user(user.id)


# -------------------------------------------------------------- user mode ----


def test_one_connection_gets_only_that_source(
    builder: RegistryBuilder, service: ConnectionService, user: User
) -> None:
    service.save(user.id, "jira", JIRA, {"site_url": SITE})

    registry, sources = builder.for_user(user.id)

    names = registry.names()
    assert names and all(name.startswith("jira_") for name in names)
    # The indexed corpus IS the demo workspace; a user answering from their own
    # Jira must never be offered it.
    assert KNOWLEDGE_BASE not in names
    assert sources == Sources(mode="user", connected=("jira",))


def test_the_demo_toggle_still_wins_over_connections(
    builder: RegistryBuilder, service: ConnectionService, demo: Registry, user: User
) -> None:
    service.save(user.id, "jira", JIRA, {})
    service.set_use_demo(user.id, True)

    registry, sources = builder.for_user(user.id)

    assert registry is demo
    assert sources.mode == "demo"


def test_two_connections_are_listed_in_source_order(
    builder: RegistryBuilder, service: ConnectionService, user: User
) -> None:
    service.save(user.id, "notion", NotionCredentials(token="ntn_t"), {})
    service.save(user.id, "jira", JIRA, {})

    _, sources = builder.for_user(user.id)

    assert sources.connected == ("jira", "notion")


def test_an_errored_connection_is_dropped_but_the_healthy_one_remains(
    builder: RegistryBuilder, service: ConnectionService, user: User
) -> None:
    service.save(user.id, "jira", JIRA, {})
    service.save(user.id, "notion", NotionCredentials(token="ntn_t"), {})
    service.mark_error(user.id, "notion", "the integration was removed")

    registry, sources = builder.for_user(user.id)

    assert sources.connected == ("jira",)
    assert all(name.startswith("jira_") for name in registry.names())


def test_every_connection_errored_is_a_run_that_starts_and_fails_honestly(
    builder: RegistryBuilder, service: ConnectionService, user: User
) -> None:
    service.save(user.id, "jira", JIRA, {})
    service.mark_error(user.id, "jira", "the token was revoked")

    with pytest.raises(NoUsableSources) as raised:
        builder.for_user(user.id)

    # The empty registry and an honest Sources come back with the error, so the
    # failed run still records what was attempted.
    assert raised.value.registry.names() == []
    assert raised.value.sources == Sources(mode="user", connected=())


# ------------------------------------------------------ failure handling ----


def test_an_undecryptable_blob_marks_the_row_and_drops_the_source(
    builder: RegistryBuilder, service: ConnectionService, user: User
) -> None:
    service.save(user.id, "jira", JIRA, {})
    service.save(user.id, "notion", NotionCredentials(token="ntn_t"), {})
    UserConnection.objects.filter(user=user, source="notion").update(
        credentials_ciphertext=b"not an envelope"
    )

    _, sources = builder.for_user(user.id)

    assert sources.connected == ("jira",)
    assert status_of(service, user, "notion") == "error"
    assert "reconnect" in service.list(user.id)[1].last_error


def test_a_stored_url_that_slipped_past_the_paste_check_cannot_be_fetched(
    builder: RegistryBuilder, service: ConnectionService, user: User
) -> None:
    """Re-vetted at construction, not only at paste time."""
    service.save(user.id, "jira", JiraCredentials(base_url=SITE, email="a@b", api_token="t"), {})
    service.save(user.id, "gmail", GmailCredentials(refresh_token="r"), {})
    cipher = build_cipher()
    UserConnection.objects.filter(user=user, source="jira").update(
        credentials_ciphertext=cipher.encrypt(
            '{"base_url": "http://169.254.169.254", "email": "a@b", "api_token": "t"}'
        )
    )
    respx.start()
    try:
        respx.post(google.TOKEN_URL).respond(json={"access_token": "a", "expires_in": 3600})
        _, sources = builder.for_user(user.id)
    finally:
        respx.stop()

    assert sources.connected == ("gmail",)
    assert status_of(service, user, "jira") == "error"


def test_a_connection_deleted_mid_build_is_dropped_silently(
    builder: RegistryBuilder,
    service: ConnectionService,
    user: User,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service.save(user.id, "jira", JIRA, {})
    service.save(user.id, "notion", NotionCredentials(token="ntn_t"), {})
    real_load = service.load

    def racing_load(user_id: UUID, source: str, cls: type) -> object:
        if source == "notion":
            UserConnection.objects.filter(user_id=user_id, source="notion").delete()
        return real_load(user_id, source, cls)

    monkeypatch.setattr(service, "load", racing_load)

    _, sources = builder.for_user(user.id)

    assert sources.connected == ("jira",)
    # Nothing to mark: the row is gone.
    assert [info.source for info in service.list(user.id)] == ["jira"]


@respx.mock
def test_a_revoked_gmail_token_marks_the_row(
    builder: RegistryBuilder, service: ConnectionService, user: User
) -> None:
    service.save(user.id, "jira", JIRA, {})
    service.save(user.id, "gmail", GmailCredentials(refresh_token="revoked"), {})
    respx.post(google.TOKEN_URL).respond(
        400, json={"error": "invalid_grant", "error_description": "Token has been expired"}
    )

    _, sources = builder.for_user(user.id)

    assert sources.connected == ("jira",)
    assert status_of(service, user, "gmail") == "error"
    assert "invalid_grant" in service.list(user.id)[0].last_error


@respx.mock
def test_a_google_hiccup_retries_the_run_rather_than_flashing_reconnect(
    builder: RegistryBuilder, service: ConnectionService, user: User
) -> None:
    service.save(user.id, "gmail", GmailCredentials(refresh_token="fine"), {})
    respx.post(google.TOKEN_URL).respond(503, json={"error": "backend_error"})

    with pytest.raises(Exception, match="oauth"):
        builder.for_user(user.id)

    # NOT marked: a transient failure must not tell the user to reconnect.
    assert status_of(service, user, "gmail") == "active"


@respx.mock
def test_a_healthy_gmail_token_is_refreshed_once_up_front(
    builder: RegistryBuilder, service: ConnectionService, user: User
) -> None:
    """Eagerly, so a revoked token is discovered where the connection can still
    be marked rather than mid-run inside a tool call."""
    service.save(user.id, "gmail", GmailCredentials(refresh_token="fine"), {})
    route = respx.post(google.TOKEN_URL).respond(json={"access_token": "a", "expires_in": 3600})

    registry, sources = builder.for_user(user.id)

    assert route.call_count == 1
    assert sources.connected == ("gmail",)
    assert all(name.startswith("gmail_") for name in registry.names())


# ---------------------------------------------------------------- the run ----


def test_a_run_with_nothing_usable_fails_with_a_trace(user: User) -> None:
    question = "why is ATLAS-145 open?"
    conversation = Conversation.objects.create(user=user, title=question)
    Message.objects.create(conversation=conversation, role="user", content=question)
    run = AgentRun.objects.create(conversation=conversation, query=question, status="pending")

    def broken(_: UUID) -> tuple[Registry, Sources]:
        raise NoUsableSources("every connection is errored", Registry(), Sources(mode="user"))

    run_agent(
        run.id,
        FakeProvider(ProviderStep(kind="plain", text="never reached")),
        registry_for_user=broken,
    )

    run.refresh_from_db()
    assert run.status == "failed"
    assert run.error == NO_USABLE_SOURCES_REASON
    started = run.events.get(type="run_started").payload
    # Honest about what it tried: the trace records user mode with nothing in it.
    assert started["sources"] == {"mode": "user", "connected": []}
    assert run.events.filter(type="run_failed").exists()


def test_a_run_for_an_account_with_nothing_connected_is_never_started(user: User) -> None:
    """The chat endpoint turns this into a conflict; reaching the worker with it
    means the connection vanished between enqueue and execution, and the task
    retries rather than failing the run."""
    conversation = Conversation.objects.create(user=user)
    run = AgentRun.objects.create(conversation=conversation, query="q", status="pending")

    def nothing(_: UUID) -> tuple[Registry, Sources]:
        raise NoSourcesConnected("no sources connected")

    with pytest.raises(NoSourcesConnected):
        run_agent(run.id, FakeProvider(), registry_for_user=nothing)

    run.refresh_from_db()
    assert run.status == "pending"


def test_the_process_wide_builder_is_built_once() -> None:
    from cortex.connections import registry as module

    module._builder = None
    with override_settings(DEMO_JIRA=False, DEMO_NOTION=False, DEMO_GMAIL=False):
        first = module.build_registry_builder()
        assert module.build_registry_builder() is first
    module._builder = None


def test_an_unknown_user_has_nothing(builder: RegistryBuilder) -> None:
    with pytest.raises(NoSourcesConnected):
        builder.for_user(uuid4())
