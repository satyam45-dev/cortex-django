"""The whole schema.

Every model sets `db_table` and `db_column` explicitly, matching the table and
column names of the Go implementation. That is not cosmetic: the two backends
are meant to be interchangeable against one database, and a Django default like
`cortex_agentrun` or an implicit `conversation_id_id` would make them two
different schemas that merely resemble each other.

Several constraints below look redundant until you know what they are load
bearing for. Those reasons are written at the constraint rather than left to be
rediscovered.
"""

from __future__ import annotations

import uuid

from django.db import models
from pgvector.django import HnswIndex, VectorField

# ----------------------------------------------------------------- identity --


class User(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, db_column="id")
    email = models.TextField(unique=True)
    name = models.TextField(null=True)
    avatar_url = models.TextField(null=True)
    # Null is legitimate: the dev, eval and bearer-token users never sign in
    # through Google. So uniqueness has to be a partial index rather than a
    # column constraint, or the second such user collides on NULL.
    google_sub = models.TextField(null=True)
    # With this on (or with zero connections) a user's runs use the shared demo
    # workspace. Demo and user sources are never mixed within one run.
    use_demo_workspace = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = "users"
        constraints = [
            models.UniqueConstraint(
                fields=["google_sub"],
                condition=models.Q(google_sub__isnull=False),
                name="users_google_sub_key",
            )
        ]

    def __str__(self) -> str:
        return self.email


# ------------------------------------------------------------ conversations --


class Conversation(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, db_column="id")
    user = models.ForeignKey(
        User, on_delete=models.CASCADE, db_column="user_id", related_name="conversations"
    )
    title = models.TextField(null=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        db_table = "conversations"
        indexes = [
            models.Index(fields=["user", "-updated_at"], name="conversations_user_updated_idx")
        ]


class Message(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, db_column="id")
    conversation = models.ForeignKey(
        Conversation, on_delete=models.CASCADE, db_column="conversation_id", related_name="messages"
    )
    role = models.TextField()
    content = models.TextField()
    # Links an assistant message to the run that produced it, so a reopened
    # conversation can resolve its [n] citation markers through the run's trace.
    #
    # SET_NULL rather than CASCADE, deliberately: deleting a run's bookkeeping
    # must not delete the conversation's visible history. Null for user messages
    # and for anything written before this link existed.
    agent_run = models.ForeignKey(
        "AgentRun",
        on_delete=models.SET_NULL,
        null=True,
        db_column="agent_run_id",
        related_name="messages",
    )
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = "messages"
        indexes = [
            models.Index(fields=["conversation", "created_at"], name="messages_conv_created_idx")
        ]
        constraints = [
            models.CheckConstraint(
                condition=models.Q(role__in=["user", "assistant"]),
                name="messages_role_check",
            )
        ]


# -------------------------------------------------------------------- runs --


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

    class Meta:
        db_table = "agent_runs"
        indexes = [
            models.Index(fields=["conversation", "-created_at"], name="agent_runs_conv_created_idx")
        ]
        constraints = [
            models.CheckConstraint(
                condition=models.Q(
                    status__in=["pending", "running", "awaiting_approval", "completed", "failed"]
                ),
                name="agent_runs_status_check",
            )
        ]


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
        db_table = "llm_calls"
        indexes = [
            models.Index(fields=["agent_run", "created_at"], name="llm_calls_run_created_idx")
        ]


class RunEvent(models.Model):
    """The append-only transcript of one run.

    This is the system's only durable record of *how* an answer was reached, and
    two features are built directly on it: the live event stream, and pause/
    resume, which rebuilds the model's entire conversation from these rows
    alone. That second one is why payload completeness is a hard requirement
    rather than a nicety — a turn that is not recorded is a turn a resumed run
    never saw.

    `seq` is gap-free per run and the unique constraint is what enforces it.
    Ordering is by seq and never by timestamp, because two events written inside
    one transaction can share a timestamp.
    """

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, db_column="id")
    agent_run = models.ForeignKey(
        AgentRun, on_delete=models.CASCADE, db_column="agent_run_id", related_name="events"
    )
    seq = models.IntegerField()
    type = models.TextField()
    payload = models.JSONField(default=dict)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = "run_events"
        constraints = [
            models.UniqueConstraint(
                fields=["agent_run", "seq"], name="run_events_agent_run_id_seq_key"
            )
        ]


# ------------------------------------------------------- tools and evidence --


class ToolCall(models.Model):
    """The queryable projection of what run_events already records.

    Duplicated on purpose: the transcript is an append-only log meant to be
    replayed in order, while this is what the trace endpoint reads and what
    answers "which tools fail most?" or "what is p95 Jira latency?". Storing a
    short result_summary rather than the whole observation keeps it cheap to
    scan; the full text stays in the event.
    """

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, db_column="id")
    agent_run = models.ForeignKey(
        AgentRun, on_delete=models.CASCADE, db_column="agent_run_id", related_name="tool_calls"
    )
    seq = models.IntegerField()
    tool_name = models.TextField()
    arguments = models.JSONField(default=dict)
    result_summary = models.TextField(null=True)
    evidence_count = models.IntegerField(default=0)
    latency_ms = models.IntegerField(null=True)
    status = models.TextField()
    error = models.TextField(null=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = "tool_calls"
        indexes = [models.Index(fields=["agent_run", "seq"], name="tool_calls_run_seq_idx")]
        constraints = [
            models.UniqueConstraint(fields=["agent_run", "seq"], name="tool_calls_run_seq_key"),
            models.CheckConstraint(
                condition=models.Q(status__in=["ok", "error"]), name="tool_calls_status_check"
            ),
        ]


class Evidence(models.Model):
    """Every citable source a run touched.

    `seq` is the citation number the model is shown and cites by: 1..N per run,
    assigned in discovery order. It is stored rather than derived from row order
    because the primary key is a uuid and "the third row" is not a stable
    concept.

    The two unique constraints do different jobs and both are needed.
    (run, seq) is the citation number. (run, source, external_id) is the per-run
    dedupe: two tool calls that both surface the same issue must produce one
    citation number, not two the model then uses interchangeably. `tool_call`
    therefore records the call that FIRST surfaced the item.
    """

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, db_column="id")
    agent_run = models.ForeignKey(
        AgentRun, on_delete=models.CASCADE, db_column="agent_run_id", related_name="evidence"
    )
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
        db_table = "evidence"
        constraints = [
            models.UniqueConstraint(fields=["agent_run", "seq"], name="evidence_run_seq_key"),
            models.UniqueConstraint(
                fields=["agent_run", "source", "external_id"], name="evidence_run_external_key"
            ),
        ]


class Citation(models.Model):
    """One row per inline [n] marker in the stored answer.

    claim_text is the sentence the marker backs, so a reader can see WHAT the
    source was cited for rather than only that it was cited somewhere.
    """

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, db_column="id")
    agent_run = models.ForeignKey(
        AgentRun, on_delete=models.CASCADE, db_column="agent_run_id", related_name="citations"
    )
    evidence = models.ForeignKey(Evidence, on_delete=models.CASCADE, db_column="evidence_id")
    marker = models.TextField()
    claim_text = models.TextField(null=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = "citations"
        constraints = [
            models.UniqueConstraint(fields=["agent_run", "marker"], name="citations_run_marker_key")
        ]


# --------------------------------------------------------------------- rag --


class Document(models.Model):
    """The indexed half of retrieval.

    Live tools answer "what is the status now"; this answers "what was written
    about it".

    content_hash is the whole idempotence story. Re-indexing is meant to be run
    often and to cost nothing when nothing changed, so an unchanged hash skips
    chunking and — the part that actually costs money — embedding.
    """

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, db_column="id")
    source = models.TextField()
    external_id = models.TextField()
    title = models.TextField(default="")
    url = models.TextField(default="")
    content = models.TextField()
    metadata = models.JSONField(default=dict)
    content_hash = models.TextField()
    source_timestamp = models.DateTimeField(null=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        db_table = "documents"
        indexes = [models.Index(fields=["source"], name="documents_source_idx")]
        constraints = [
            models.UniqueConstraint(
                fields=["source", "external_id"], name="documents_source_external_key"
            )
        ]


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
        db_table = "document_chunks"
        constraints = [
            models.UniqueConstraint(
                fields=["document", "chunk_index"], name="document_chunks_doc_index_key"
            )
        ]
        # HNSW rather than ivfflat. ivfflat builds its list structure from the
        # rows present when the index is created, and this one is created on an
        # empty table by a migration — so it would need a rebuild after the
        # first index run to be worth anything. HNSW is incremental and needs no
        # training pass.
        #
        # vector_cosine_ops must match the query operator (<=>). An index built
        # for a different distance is silently ignored by the planner, which
        # presents as "pgvector is slow" rather than as a mistake.
        indexes = [
            HnswIndex(
                name="document_chunks_embedding_idx",
                fields=["embedding"],
                m=16,
                ef_construction=64,
                opclasses=["vector_cosine_ops"],
            )
        ]


# ------------------------------------------------------ keys and connections --


class UserLLMKey(models.Model):
    """Bring-your-own-key: one LLM key per user, ciphertext only.

    'gemini' is admitted by the constraint so adding the provider later is an
    implementation rather than a migration; the API rejects it until one lands.
    """

    user = models.OneToOneField(
        User, primary_key=True, on_delete=models.CASCADE, db_column="user_id"
    )
    provider = models.TextField()
    key_ciphertext = models.BinaryField()
    key_last4 = models.TextField()
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        db_table = "user_llm_keys"
        constraints = [
            models.CheckConstraint(
                condition=models.Q(provider__in=["openai", "gemini"]),
                name="user_llm_keys_provider_check",
            )
        ]


class UserConnection(models.Model):
    """One user's credential for one source, ciphertext only.

    `identity` holds display facts — site URL, account name, mailbox address —
    and never secrets: it is what the connections page may show back.

    status='error' means the stored credential stopped working. The row is kept
    so the UI can say "reconnect" and the user's runs stay in user mode; an
    errored source is dropped from the run's tool registry, never silently
    replaced by demo data.
    """

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, db_column="id")
    user = models.ForeignKey(
        User, on_delete=models.CASCADE, db_column="user_id", related_name="connections"
    )
    source = models.TextField()
    credentials_ciphertext = models.BinaryField()
    identity = models.JSONField(default=dict)
    status = models.TextField(default="active")
    last_error = models.TextField(null=True)
    # Writes are off until a user turns them on for a specific source, and the
    # default is what makes that meaningful: an existing read connection cannot
    # start proposing writes because a later migration ran.
    writes_enabled = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        db_table = "user_connections"
        constraints = [
            models.UniqueConstraint(
                fields=["user", "source"], name="user_connections_user_source_key"
            ),
            models.CheckConstraint(
                condition=models.Q(source__in=["jira", "notion", "gmail"]),
                name="user_connections_source_check",
            ),
            models.CheckConstraint(
                condition=models.Q(status__in=["active", "error"]),
                name="user_connections_status_check",
            ),
        ]


# ----------------------------------------------------------------- actions --


class AgentAction(models.Model):
    """Every write is a row here before it is an effect anywhere else.

    The agent proposes, a human decides, a job executes — and this table is the
    only thing connecting those three. It is also the audit trail, which is why
    the proposal and the decision are separate columns rather than one payload
    being overwritten: comparing them is how anyone later answers "did a human
    change this before it went out?", and an overwrite would destroy exactly
    that answer.

    status is a one-way lifecycle:
        pending -> approved -> executing -> executed | failed
        pending -> rejected | expired
    Every transition is a conditional UPDATE guarded on the expected current
    status, so two concurrent approvals cannot both win — the second matches no
    row. That compare-and-set is the whole idempotency story, and it matters
    because a retried execution must not send a second email.
    """

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, db_column="id")
    agent_run = models.ForeignKey(
        AgentRun, on_delete=models.CASCADE, db_column="agent_run_id", related_name="actions"
    )
    # Denormalized from the run's conversation on purpose. Ownership lives on
    # conversations.user_id, but this row outlives the question that produced it
    # as an audit record, and every ownership check on it would otherwise be a
    # two-join reach through agent_runs. It is also the column that makes "who
    # could have sent this?" answerable directly.
    user = models.ForeignKey(
        User, on_delete=models.CASCADE, db_column="user_id", related_name="actions"
    )
    source = models.TextField()
    # The specific capability, e.g. 'gmail.send'. Deliberately NOT constrained:
    # the set grows with every write tool, and the executor registry is what
    # actually decides whether an action name can be performed. An unknown name
    # there is a failed action, not a corrupted row.
    action = models.TextField()
    # Exactly what the agent asked for, verbatim. The approval UI renders this
    # field by field rather than summarizing it: approving a summary of an email
    # is not approving the email.
    proposed_payload = models.JSONField()
    # What the human approved. Null until then, and may differ from the
    # proposal — editing before approving is a first-class outcome, and this
    # column is what executes.
    final_payload = models.JSONField(null=True)
    status = models.TextField(default="pending")
    # Derived, not random: a hash over the run, the action and the canonical
    # payload. If the agent-run job is retried after a crash mid-loop, the
    # re-proposal hashes to the same key and the insert collides instead of
    # queueing a second identical email for approval.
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
        db_table = "agent_actions"
        indexes = [
            # The run's pending set, read on every resume decision.
            models.Index(fields=["agent_run", "status"], name="agent_actions_run_status_idx"),
            # Serves the audit list (newest first) and the hourly write limit.
            models.Index(fields=["user", "-proposed_at"], name="agent_actions_user_time_idx"),
            # The expiry sweep. Partial, because pending is a transient state and
            # the terminal rows it excludes are the vast majority over time.
            models.Index(
                fields=["proposed_at"],
                condition=models.Q(status="pending"),
                name="agent_actions_pending_idx",
            ),
        ]
        constraints = [
            models.CheckConstraint(
                condition=models.Q(source__in=["gmail", "jira", "notion"]),
                name="agent_actions_source_check",
            ),
            models.CheckConstraint(
                condition=models.Q(
                    status__in=[
                        "pending",
                        "approved",
                        "rejected",
                        "executing",
                        "executed",
                        "failed",
                        "expired",
                    ]
                ),
                name="agent_actions_status_check",
            ),
        ]


# ------------------------------------------------------------------- evals --


class EvalRun(models.Model):
    """One row per evaluation-suite invocation, so answer-quality regressions
    are visible across runs.

    Per-case detail lives in the JSONL results files, not here — this table is
    for trend lines, not forensics. started_at is written explicitly by the
    runner so the results filename, this row and the printed report all carry
    one timestamp.
    """

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, db_column="id")
    git_sha = models.TextField()
    started_at = models.DateTimeField()
    metrics = models.JSONField()

    class Meta:
        db_table = "eval_runs"
