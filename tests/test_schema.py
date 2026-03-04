"""The database schema as it exists in Postgres.

Asserted against the real database rather than against the model definitions,
because the thing that has to be right is what the migration produced. A model
with the wrong `db_table` still passes every ORM test — the ORM uses the same
wrong name for reading and writing — and only diverges from the Go backend, or
from a hand-written query, which is precisely where it would be found last.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator

import pytest
from django.core.management import call_command
from django.db import IntegrityError, connection, transaction

from cortex.models import AgentRun, Conversation, Message, ToolCall, User

pytestmark = pytest.mark.django_db

# The Go implementation's table names. `sessions` is deliberately absent:
# django.contrib.sessions provides the same design (a server-side revocable row,
# a hashed key in the cookie) and re-implementing it would be rewriting a
# well-tested wheel.
GO_TABLES = [
    "agent_actions",
    "agent_runs",
    "citations",
    "conversations",
    "document_chunks",
    "documents",
    "eval_runs",
    "evidence",
    "llm_calls",
    "messages",
    "run_events",
    "tool_calls",
    "user_connections",
    "user_llm_keys",
    "users",
]


def scalar_rows(sql: str, *params: object) -> list[tuple[object, ...]]:
    with connection.cursor() as cursor:
        cursor.execute(sql, list(params))
        return list(cursor.fetchall())


def test_no_model_change_is_missing_its_migration() -> None:
    """The single most common Django regression, and an invisible one.

    A model edited without a migration compiles, type-checks and passes every
    test against a development database that already has the column — and then
    fails on deploy. Go has no equivalent failure mode, because sqlc regenerates
    from the DDL.
    """
    try:
        call_command("makemigrations", "--check", "--dry-run", verbosity=0)
    except SystemExit as exc:  # --check exits non-zero when changes are pending
        pytest.fail(f"model changes have no migration (exit {exc.code})")


def test_every_go_table_exists_under_its_go_name() -> None:
    present = {
        row[0]
        for row in scalar_rows(
            "SELECT table_name FROM information_schema.tables WHERE table_schema = 'public'"
        )
    }
    assert set(GO_TABLES) <= present


def test_both_extensions_are_installed() -> None:
    installed = {row[0] for row in scalar_rows("SELECT extname FROM pg_extension")}
    assert {"pgcrypto", "vector"} <= installed


def test_document_chunks_carries_an_hnsw_cosine_index() -> None:
    """HNSW rather than ivfflat, and cosine rather than L2 — both load-bearing.

    ivfflat builds its list structure from the rows present when the index is
    created, and this one is created on an empty table by a migration: it would
    need a rebuild after the first crawl to be worth anything. HNSW is
    incremental.

    The opclass has to match the query operator `<=>`. An index built for a
    different distance is silently ignored by the planner, which reads as
    "pgvector is slow" rather than as a mistake.
    """
    rows = scalar_rows(
        "SELECT indexdef FROM pg_indexes WHERE tablename = 'document_chunks' AND indexname = %s",
        "document_chunks_embedding_idx",
    )
    assert rows, "the embedding index is missing"
    indexdef = str(rows[0][0])
    assert "USING hnsw" in indexdef
    assert "vector_cosine_ops" in indexdef


def conversation_for(user: User) -> Conversation:
    return Conversation.objects.create(user=user, title="t")


@pytest.fixture
def owner(db: None) -> User:
    return User.objects.create(email="schema@example.com")


@pytest.fixture
def run(owner: User) -> Iterator[AgentRun]:
    yield AgentRun.objects.create(conversation=conversation_for(owner), query="q", status="pending")


def test_message_role_check_rejects_an_unknown_role(owner: User) -> None:
    conversation = conversation_for(owner)
    with pytest.raises(IntegrityError), transaction.atomic():
        Message.objects.create(conversation=conversation, role="system", content="c")


def test_agent_run_status_check_rejects_an_unknown_status(owner: User) -> None:
    conversation = conversation_for(owner)
    with pytest.raises(IntegrityError), transaction.atomic():
        AgentRun.objects.create(conversation=conversation, query="q", status="thinking")


def test_tool_call_status_check_rejects_an_unknown_status(run: AgentRun) -> None:
    with pytest.raises(IntegrityError), transaction.atomic():
        ToolCall.objects.create(agent_run=run, seq=1, tool_name="t", status="maybe")


def test_run_event_seq_is_unique_within_a_run(run: AgentRun) -> None:
    """`seq` is the transcript's ordering, and ordering by timestamp is not an
    option: two events written in one transaction share a timestamp."""
    from cortex.models import RunEvent

    RunEvent.objects.create(agent_run=run, seq=1, type="run_started")
    with pytest.raises(IntegrityError), transaction.atomic():
        RunEvent.objects.create(agent_run=run, seq=1, type="run_started")


def test_evidence_dedupes_per_run_on_source_and_external_id(run: AgentRun) -> None:
    """Two tool calls that both surface the same issue must produce one citation
    number, not two the model can then use interchangeably."""
    from cortex.models import Evidence

    Evidence.objects.create(agent_run=run, seq=1, source="jira", external_id="ATLAS-145")
    with pytest.raises(IntegrityError), transaction.atomic():
        Evidence.objects.create(agent_run=run, seq=2, source="jira", external_id="ATLAS-145")


def test_deleting_a_run_keeps_the_conversation_history(owner: User) -> None:
    """`messages.agent_run_id` is SET NULL, not CASCADE: deleting a run's
    bookkeeping must not delete the conversation's visible history."""
    conversation = conversation_for(owner)
    run = AgentRun.objects.create(conversation=conversation, query="q", status="completed")
    message = Message.objects.create(
        conversation=conversation, role="assistant", content="a", agent_run=run
    )

    run.delete()

    message.refresh_from_db()
    assert message.agent_run_id is None


def test_two_users_without_a_google_subject_do_not_collide(db: None) -> None:
    """Uniqueness on google_sub is a partial index for a reason: the dev, eval
    and bearer-token users never sign in through Google, and a plain unique
    column would make the second such user a constraint violation."""
    User.objects.create(email=f"a-{uuid.uuid4()}@example.com")
    User.objects.create(email=f"b-{uuid.uuid4()}@example.com")
    assert User.objects.filter(google_sub__isnull=True).count() >= 2
