"""Database models over the schema both backends share."""

from __future__ import annotations

import uuid

from django.contrib.postgres.fields import ArrayField
from django.db import models
from pgvector.django import VectorField


class User(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, db_column="id")
    email = models.TextField(unique=True)
    name = models.TextField(null=True)
    avatar_url = models.TextField(null=True)
    # Null for the dev, eval and bearer users, so uniqueness must be partial.
    google_sub = models.TextField(null=True)
    use_demo_workspace = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        managed = False
        db_table = "users"

    def __str__(self) -> str:
        return self.email


class Conversation(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, db_column="id")
    user = models.ForeignKey(
        User, on_delete=models.CASCADE, db_column="user_id", related_name="conversations"
    )
    title = models.TextField(null=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        managed = False
        db_table = "conversations"


class Message(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, db_column="id")
    conversation = models.ForeignKey(
        Conversation, on_delete=models.CASCADE, db_column="conversation_id", related_name="messages"
    )
    role = models.TextField()
    content = models.TextField()
    # Lets a reopened conversation resolve its [n] markers through the run's trace.
    # SET_NULL, not CASCADE: deleting a run must not delete visible history.
    agent_run = models.ForeignKey(
        "AgentRun",
        on_delete=models.SET_NULL,
        null=True,
        db_column="agent_run_id",
        related_name="messages",
    )
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        managed = False
        db_table = "messages"


class AgentRun(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, db_column="id")
    conversation = models.ForeignKey(
        Conversation, on_delete=models.CASCADE, db_column="conversation_id", related_name="runs"
    )
    query = models.TextField()
    status = models.TextField(default="pending")
    model = models.TextField(null=True)
    answer = models.TextField(null=True)
    error = models.TextField(null=True)
    latency_ms = models.IntegerField(null=True)
    input_tokens = models.IntegerField(null=True)
    output_tokens = models.IntegerField(null=True)
    created_at = models.DateTimeField(auto_now_add=True)
    finished_at = models.DateTimeField(null=True)
    # The sources chosen for this question; null means every source the
    # workspace has. Read again on resume so a paused run keeps its tools.
    sources = ArrayField(models.TextField(), null=True)

    class Meta:
        managed = False
        db_table = "agent_runs"


class LLMCall(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, db_column="id")
    agent_run = models.ForeignKey(
        AgentRun, on_delete=models.CASCADE, db_column="agent_run_id", related_name="llm_calls"
    )
    purpose = models.TextField()
    model = models.TextField()
    input_tokens = models.IntegerField(null=True)
    output_tokens = models.IntegerField(null=True)
    latency_ms = models.IntegerField(null=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        managed = False
        db_table = "llm_calls"


class RunEvent(models.Model):
    """Append-only transcript of a run. Pause/resume rebuilds the model's whole
    conversation from these rows, so payloads must be complete enough to replay."""

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, db_column="id")
    agent_run = models.ForeignKey(
        AgentRun, on_delete=models.CASCADE, db_column="agent_run_id", related_name="events"
    )
    # Ordering is by seq, never by timestamp: events written in one transaction
    # share a timestamp. The unique constraint keeps seq gap-free.
    seq = models.IntegerField()
    type = models.TextField()
    payload = models.JSONField(default=dict)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        managed = False
        db_table = "run_events"


class ToolCall(models.Model):
    """Queryable projection of what the transcript already records; the trace
    endpoint reads this rather than replaying events."""

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, db_column="id")
    agent_run = models.ForeignKey(
        AgentRun, on_delete=models.CASCADE, db_column="agent_run_id", related_name="tool_calls"
    )
    seq = models.IntegerField()
    tool_name = models.TextField()
    arguments = models.JSONField(default=dict)
    # A summary rather than the whole observation, so this stays cheap to scan.
    result_summary = models.TextField(null=True)
    evidence_count = models.IntegerField(default=0)
    latency_ms = models.IntegerField(null=True)
    status = models.TextField()
    error = models.TextField(null=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        managed = False
        db_table = "tool_calls"


class Evidence(models.Model):
    """Citable sources a run touched. seq is the citation number the model cites by."""

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, db_column="id")
    agent_run = models.ForeignKey(
        AgentRun, on_delete=models.CASCADE, db_column="agent_run_id", related_name="evidence"
    )
    # The call that FIRST surfaced this item; later calls reuse its number.
    tool_call = models.ForeignKey(
        ToolCall, on_delete=models.SET_NULL, null=True, db_column="tool_call_id"
    )
    seq = models.IntegerField()
    source = models.TextField()
    external_id = models.TextField()
    title = models.TextField(null=True)
    url = models.TextField(null=True)
    snippet = models.TextField(null=True)
    source_timestamp = models.DateTimeField(null=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        managed = False
        db_table = "evidence"


class Citation(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, db_column="id")
    agent_run = models.ForeignKey(
        AgentRun, on_delete=models.CASCADE, db_column="agent_run_id", related_name="citations"
    )
    evidence = models.ForeignKey(Evidence, on_delete=models.CASCADE, db_column="evidence_id")
    marker = models.TextField()
    # The sentence the marker backs, so a reader sees what was cited for what.
    claim_text = models.TextField(null=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        managed = False
        db_table = "citations"


class Document(models.Model):
    """Indexed retrieval: live tools answer what the status is now, this answers
    what was written about it."""

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, db_column="id")
    source = models.TextField()
    external_id = models.TextField()
    title = models.TextField(default="")
    url = models.TextField(default="")
    content = models.TextField()
    metadata = models.JSONField(default=dict)
    # An unchanged hash skips chunking and — the part that costs money — embedding.
    content_hash = models.TextField()
    source_timestamp = models.DateTimeField(null=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        managed = False
        db_table = "documents"


class DocumentChunk(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, db_column="id")
    document = models.ForeignKey(
        Document, on_delete=models.CASCADE, db_column="document_id", related_name="chunks"
    )
    chunk_index = models.IntegerField()
    content = models.TextField()
    embedding = VectorField(dimensions=1536)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        managed = False
        db_table = "document_chunks"


class IndexJob(models.Model):
    """When a source's crawl last finished, and nothing else."""

    source = models.TextField(primary_key=True)
    finished_at = models.DateTimeField(null=True)
    # A short-lived lease, and the Celery replacement for River's UniqueOpts:
    # enqueueing beside a running crawl must be a no-op, not a second crawl.
    locked_until = models.DateTimeField(null=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        db_table = "index_jobs"


class UserLLMKey(models.Model):
    user = models.OneToOneField(
        User, primary_key=True, on_delete=models.CASCADE, db_column="user_id"
    )
    # 'gemini' is admitted so adding it later is an implementation, not a migration.
    provider = models.TextField()
    key_ciphertext = models.BinaryField()
    key_last4 = models.TextField()
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        managed = False
        db_table = "user_llm_keys"


class UserConnection(models.Model):
    """One user's credential for one source. `identity` holds display facts only."""

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, db_column="id")
    user = models.ForeignKey(
        User, on_delete=models.CASCADE, db_column="user_id", related_name="connections"
    )
    source = models.TextField()
    credentials_ciphertext = models.BinaryField()
    identity = models.JSONField(default=dict)
    # 'error' keeps the row so the UI can say reconnect; an errored source is
    # dropped from the run's registry, never replaced by demo data.
    status = models.TextField(default="active")
    last_error = models.TextField(null=True)
    # Off by default, so an existing read connection cannot start proposing
    # writes because a later migration ran.
    writes_enabled = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        managed = False
        db_table = "user_connections"


class AgentAction(models.Model):
    """Every write is a row here before it is an effect anywhere else: the agent
    proposes, a human decides, a job executes."""

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, db_column="id")
    agent_run = models.ForeignKey(
        AgentRun, on_delete=models.CASCADE, db_column="agent_run_id", related_name="actions"
    )
    # Denormalized from the run's conversation: this row outlives the question
    # as an audit record, and answers "who could have sent this?" directly.
    user = models.ForeignKey(
        User, on_delete=models.CASCADE, db_column="user_id", related_name="actions"
    )
    source = models.TextField()
    # Unconstrained on purpose: the executor registry decides what can run, and
    # an unknown name there is a failed action rather than a corrupted row.
    action = models.TextField()
    # Kept separate from final_payload so "did a human change this?" stays
    # answerable; overwriting one would destroy exactly that answer.
    proposed_payload = models.JSONField()
    final_payload = models.JSONField(null=True)
    # One-way lifecycle, advanced only by conditional UPDATEs so two concurrent
    # approvals cannot both win and a retry cannot send a second email.
    status = models.TextField(default="pending")
    # Hash over (run, action, canonical payload): a retried run re-proposing the
    # same write collides here instead of queueing a duplicate for approval.
    idempotency_key = models.TextField(unique=True)
    reject_reason = models.TextField(null=True)
    result = models.JSONField(null=True)
    error = models.TextField(null=True)
    proposed_at = models.DateTimeField(auto_now_add=True)
    decided_at = models.DateTimeField(null=True)
    executed_at = models.DateTimeField(null=True)
    decided_by = models.ForeignKey(
        User,
        on_delete=models.SET_NULL,
        null=True,
        db_column="decided_by",
        related_name="decided_actions",
    )

    class Meta:
        managed = False
        db_table = "agent_actions"


class EvalRun(models.Model):
    """One row per evaluation run, for trend lines. Per-case detail lives in the
    JSONL results files."""

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, db_column="id")
    git_sha = models.TextField()
    started_at = models.DateTimeField()
    metrics = models.JSONField()

    class Meta:
        managed = False
        db_table = "eval_runs"


class Session(models.Model):
    """A sign-in."""

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, db_column="id")
    user = models.ForeignKey(
        User, on_delete=models.CASCADE, db_column="user_id", related_name="sessions"
    )
    token_hash = models.BinaryField(unique=True)
    created_at = models.DateTimeField(auto_now_add=True)
    expires_at = models.DateTimeField()
    last_seen_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        managed = False
        db_table = "sessions"


class UserPassword(models.Model):
    """Kept off `users` so loading a user never loads a password hash with it."""

    user = models.OneToOneField(
        User, primary_key=True, on_delete=models.CASCADE, db_column="user_id"
    )
    hash = models.TextField()
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        managed = False
        db_table = "user_passwords"


class PasswordLink(models.Model):
    """A mailed set-password link, keyed by the token's SHA-256. Keyed by email,
    not user, because a new account has no user row until the link is used."""

    token_hash = models.BinaryField(primary_key=True)
    email = models.TextField()
    expires_at = models.DateTimeField()
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        managed = False
        db_table = "password_links"
