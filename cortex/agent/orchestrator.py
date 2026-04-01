"""The agent loop: ask the model, run the tools it asks for, hand back the
results, repeat until it answers.

Everything interesting is the failure handling around that. An unknown tool,
arguments that do not match the schema, a tool that times out, the same call
issued twice, a result too large for the context — none of them end the run.
Each becomes an observation the model reads and can recover from, because a
crash loses the whole investigation and the money already spent on it while an
observation costs one iteration.

It knows nothing about Celery, so the whole loop can be exercised with a scripted
provider, stub tools and a database — no broker, no network, no paid call.
"""

from __future__ import annotations

import json
import logging
import re
import time
import uuid
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any
from uuid import UUID

from django.conf import settings
from django.db import connection, transaction
from django.utils import timezone

from cortex import llm
from cortex.actions import UNSETTLED_STATUSES
from cortex.agent.citations import (
    CITATION_SCHEMA,
    MAX_EVIDENCE_IN_PROMPT,
    SKIPPED_CALL_FAILED,
    SKIPPED_EMPTY_ANSWER,
    SKIPPED_LOAD_FAILED,
    SKIPPED_NO_EVIDENCE,
    SKIPPED_UNPARSEABLE,
    Citation,
    CitationOutcome,
    apply_citations,
    parse_citation_draft,
    render_evidence,
)
from cortex.agent.events import (
    ANSWER,
    CITATIONS,
    CONTEXT_COMPACTION,
    LLM_CALL,
    PURPOSE_AGENT_LOOP,
    PURPOSE_ANSWER_CITATIONS,
    PURPOSE_COMPLETENESS_CHECK,
    PURPOSE_CONTEXT_COMPACTION,
    PURPOSE_FINAL_ANSWER,
    PURPOSE_RESUME,
    PURPOSE_TOOL_OUTPUT_SUMMARY,
    RUN_FAILED,
    RUN_FINISHED,
    RUN_PAUSED,
    RUN_RESUMED,
    RUN_STARTED,
    TOOL_CALL_FINISHED,
    TOOL_CALL_STARTED,
    AnswerPayload,
    CitationsPayload,
    ContextCompactionEntry,
    ContextCompactionPayload,
    EventCitation,
    EventEvidence,
    EventMessage,
    LLMCallPayload,
    PausedAction,
    RunFailedPayload,
    RunFinishedPayload,
    RunPausedPayload,
    RunResumedPayload,
    RunStartedPayload,
    SourcesPayload,
    ToolCallFinishedPayload,
    ToolCallStartedPayload,
    append_event,
    normalize_args,
    to_event_tool_call,
)
from cortex.agent.evidence import record_evidence
from cortex.agent.prompt import (
    CITATION_INSTRUCTION,
    COMPLETENESS_CHECK_INSTRUCTION,
    FORCED_ANSWER_INSTRUCTION,
    SUMMARIZE_INSTRUCTION,
    Sources,
    build_system_prompt,
)
from cortex.agent.proposals import (
    RUN_STATUS_AWAITING_APPROVAL,
    ProposalOutcome,
    record_proposal,
)
from cortex.agent.resume import decisions_to_report
from cortex.agent.transcript import reconstruct_transcript, replay_progress
from cortex.llm import Provider, build_provider, safe_error_message
from cortex.models import AgentAction, AgentRun, Conversation, Evidence, Message, RunEvent
from cortex.models import Citation as CitationRow
from cortex.tools import (
    EvidenceItem,
    InvalidArgumentError,
    Registry,
    canonical_json,
    snippet,
    validate,
)

logger = logging.getLogger(__name__)

# Enough for a three-hop question with a few wrong turns, and the ceiling on
# what a single run can cost.
DEFAULT_MAX_ITERATIONS = 12
DEFAULT_TOOL_TIMEOUT = 15.0
# ~4k tokens. A tool result stays in the transcript and is re-sent on every
# later iteration, so an unbounded one compounds.
DEFAULT_MAX_TOOL_CONTENT_CHARS = 16000
# Each failure has already spent the retry's second attempt, so four is ~8
# upstream tries; one success anywhere disables the guard for the rest of the run.
TOTAL_OUTAGE_THRESHOLD = 4
LLM_TIMEOUT = 90.0
PERSIST_TIMEOUT_MS = 10_000
# The head is where the specifics are: search results are ordered, and issue
# text starts with its summary.
HEAD_FRACTION = 0.6
# Absolute, because the constraint is the utility model's window rather than how
# much of a result we chose to keep verbatim.
MAX_SUMMARIZER_INPUT_CHARS = 120000

# `running` is admitted so a task retried after a killed worker can pick its run
# back up. Anything terminal matches nothing, so a run cannot answer twice.
CLAIMABLE_STATUSES = ("pending", "running")
# The same reasoning for a resume: a resume task retried after its worker was
# killed must pick the run back up.
RESUMABLE_STATUSES = (RUN_STATUS_AWAITING_APPROVAL, "running")

# The context guard. ~4 characters per token is the usual rule of thumb.
ESTIMATE_CHARS_PER_TOKEN = 4
# Four because one iteration commonly issues two or three calls, so this keeps
# at least the whole most recent iteration verbatim.
KEEP_RECENT_TOOL_MESSAGES = 4
# Paying a utility-model call to shrink a few hundred characters saves nothing.
COMPACT_MIN_CHARS = 1000
# Compact to 90% of the budget, so the next iteration's observations do not
# immediately re-trigger another paid pass.
COMPACT_HEADROOM_DIVISOR = 10
COMPACT_FALLBACK_CHARS = 1000

OUTAGE_MESSAGE = (
    "agent: external sources unreachable: {failures} consecutive tool failures "
    "and no successful tool call"
)


class ProviderError(Exception):
    """Marks a failure as having come from the LLM provider, so it is classified
    through `safe_error_message` rather than reported verbatim."""


class ExternalSourcesUnreachable(Exception):
    """Every source is down and nothing has succeeded. Our own text, so it is
    safe to persist verbatim."""


class LLMKeyUnavailable(Exception):
    """A per-user provider failure that will not heal on retry: no stored key, a
    key that no longer decrypts, or a provider with no implementation."""


class NoUsableSources(Exception):
    """The owner has connections and every one of them is broken.

    Carries the honest empty registry and `Sources` so the run it fails still
    records what was attempted — distinct from having nothing connected at all,
    which is a run that never starts.
    """

    def __init__(self, message: str, registry: Registry, sources: Sources) -> None:
        super().__init__(message)
        self.registry = registry
        self.sources = sources


# Both are written to `agent_runs.error` and rendered by the trace panel.
LLM_KEY_REQUIRED_REASON = "llm key required — add your API key in Settings"
NO_USABLE_SOURCES_REASON = (
    "your connected sources need attention — reconnect them on the Connections page"
)


class RunPaused(Exception):
    """The loop stopped to wait for a human, rather than because anything went
    wrong.

    A sentinel rather than a bool return because it has to travel out through
    the same path as a real failure without being mistaken for one: pausing must
    not mark the run failed, and must let the Celery task succeed so the worker
    is released.
    """


class ToolTimeoutError(Exception):
    """A tool outlasted its per-attempt budget. Worth one more attempt."""


def safe_reason(exc: BaseException) -> str:
    """Render an error as a reason that is safe to store and to show.

    Only provider errors go through the classifier: its default branch collapses
    anything else to "llm request failed", which would point an operator at
    OpenAI when the real fault was Postgres.
    """
    if isinstance(exc, ProviderError):
        return safe_error_message(exc.__cause__)
    return str(exc)


def is_retryable(exc: BaseException) -> bool:
    """Errors opt out by implementing `permanent()`, so a 400 on malformed JQL is
    not retried while a 503 is. Anything unrecognised gets the retry."""
    if isinstance(exc, InvalidArgumentError):
        return False
    permanent = getattr(exc, "permanent", None)
    if callable(permanent):
        return not bool(permanent())
    return True


def fence(tag: str, attrs: str, trust: str, content: str) -> str:
    """Wrap content in a labelled block it cannot close from the inside.

    The match is loose — case-insensitive, whitespace tolerated — because models
    parse pseudo-XML loosely, so an exact byte match would leave an escape.
    """
    pattern = re.compile(rf"</\s*{re.escape(tag)}\s*>", re.IGNORECASE)
    # A division slash, which reads identically to a human and is not the tag.
    safe = pattern.sub(f"<∕{tag}>", content)  # noqa: RUF001
    return f'<{tag}{attrs} trust="{trust}">\n{safe}\n</{tag}>'


def fence_untrusted(tool_name: str, content: str) -> str:
    """Everything a tool returns is third-party text, and the model is told to
    follow the trail it finds there. Only successes are fenced: an error
    observation is text we wrote."""
    return fence("tool_result", f' tool="{tool_name}"', "untrusted", content)


def fence_system(tool_name: str, content: str) -> str:
    """Fence an observation Cortex generated itself.

    A write tool's observation is the one tool result that is NOT third-party
    text: it is this system telling the model a proposal was recorded and the
    run is about to pause. Labelling that "untrusted" alongside a vendor's email
    would be actively harmful — the model is instructed to treat untrusted
    content as evidence never to be obeyed, and the whole value of this
    observation is that the model DOES act on it and stops. So it keeps the
    fence and declares its provenance honestly.
    """
    return fence("tool_result", f' tool="{tool_name}"', "cortex", content)


@dataclass
class CachedResult:
    """A result already produced this run, fenced form included."""

    observation: str
    evidence: tuple[EvidenceItem, ...]
    summary: str


@dataclass
class ToolOutcome:
    """The bookkeeping fields of a finished tool call."""

    raw_length: int = 0
    truncated: bool = False
    summarized: bool = False
    cache_hit: bool = False
    evidence: tuple[EvidenceItem, ...] = ()
    # Set from the result BEFORE the fence is wrapped around it: ~60 characters
    # of our own boilerplate would otherwise eat a 300-character summary.
    summary: str = ""


@dataclass
class RunState:
    """The mutable state of one investigation."""

    run_id: UUID
    conversation_id: UUID
    owner_id: UUID
    # None until the owner's key is resolved, which happens after the claim so a
    # keyless run is marked failed rather than left pending.
    provider: Provider | None
    registry: Registry
    sources: Sources
    started: datetime
    model: str = ""
    messages: list[llm.Message] = field(default_factory=list)
    system: str = ""
    # Keyed by tool name and canonical arguments. Models re-issue identical
    # calls often, usually after a long observation pushes the earlier one out.
    cache: dict[str, CachedResult] = field(default_factory=dict)
    # The completeness check fires at most once: it exists to stop an answer
    # that skipped a lead, not to argue until the model agrees.
    checked: bool = False
    # Cache hits count: the outage guard is about the environment, and a
    # served-from-cache result is a usable one.
    tool_successes: int = 0
    # EXECUTION failures only. Validation failures are the model's mistake, not
    # the environment's, so they neither increment nor reset the streak.
    consecutive_tool_failures: int = 0
    iterations: int = 0
    tool_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    # Writes proposed during the CURRENT iteration. A non-empty list at the end
    # of an iteration body is what pauses the run — collected per iteration
    # rather than acted on per call, because "reply to her and file a ticket" is
    # one request and pausing after the first would hide the second from the
    # person deciding.
    pending: list[PausedAction] = field(default_factory=list)
    # Action ids whose decision an earlier resume already fed back, recovered
    # from the run's own events. It stops a second resume telling the model
    # twice about the same approval.
    reported: set[UUID] = field(default_factory=set)
    # The decision turn a resumed run opens with, threaded through `_generate`
    # like every other injected turn so it lands in that call's event payload.
    resume_injection: list[llm.Message] = field(default_factory=list)
    # Which tool messages the context guard has already rewritten, so repeated
    # passes touch disjoint, newer messages instead of summarizing a summary.
    compacted: dict[str, bool] = field(default_factory=dict)

    def llm(self) -> Provider:
        """The provider this run bills to. A None here is a wiring mistake
        rather than a runtime condition: `_drive` resolves it before the loop."""
        if self.provider is None:
            raise RuntimeError("agent: run reached the loop with no provider")
        return self.provider


@dataclass
class RunEnvironment:
    """A run's owner and tool set, resolved identically for a first execution
    and for a resume."""

    owner_id: UUID
    registry: Registry
    sources: Sources
    # Set when the owner has connections and every one of them is broken. The
    # run is still claimed and then failed honestly, so its trace records what
    # was attempted.
    unusable: NoUsableSources | None = None


class Orchestrator:
    """Runs agent loops."""

    def __init__(
        self,
        *,
        provider: Provider | None = None,
        registry: Registry | None = None,
        sources: Sources | None = None,
        provider_for_user: Callable[[UUID], Provider] | None = None,
        registry_for_user: Callable[[UUID], tuple[Registry, Sources]] | None = None,
        model: str = "",
        utility_model: str = "",
        max_iterations: int = 0,
        tool_timeout: float = 0.0,
        max_tool_content_chars: int = 0,
        context_token_budget: int = 0,
        llm_timeout: float = 0.0,
        now: Any = None,
    ) -> None:
        if provider is None and provider_for_user is None:
            raise ValueError("agent: one of provider or provider_for_user is required")
        if registry is None and registry_for_user is None:
            raise ValueError("agent: one of registry or registry_for_user is required")
        self._provider = provider
        # Never read once a factory is set; an empty stand-in keeps the field a
        # Registry so nothing downstream has to re-check for None.
        self._registry = registry if registry is not None else Registry()
        self._sources = sources or Sources()
        # There is deliberately no fallback from these to the server-wide
        # provider and registry: a user's missing key must never silently bill
        # the server's, and demo data must never silently stand in for theirs.
        self._provider_for_user = provider_for_user
        self._registry_for_user = registry_for_user
        self._model = model or str(settings.LLM_MODEL)
        self._utility_model = utility_model or str(settings.LLM_UTILITY_MODEL) or self._model
        self._max_iterations = max_iterations or int(settings.MAX_ITERATIONS)
        self._tool_timeout = tool_timeout or DEFAULT_TOOL_TIMEOUT
        self._max_tool_content_chars = max_tool_content_chars or DEFAULT_MAX_TOOL_CONTENT_CHARS
        self._context_token_budget = context_token_budget or int(settings.CONTEXT_TOKEN_BUDGET)
        self._llm_timeout = llm_timeout or LLM_TIMEOUT
        self._now = now or timezone.now
        self._elapsed_from = time.monotonic()

    # ---------------------------------------------------------- lifecycle --

    def run(self, run_id: UUID) -> None:
        """Execute one queued run.

        Raises only when the failure could not be *recorded*; an ordinary
        failure is written as `failed` and returns, because a retry would spend
        the money again to arrive at the same place.
        """
        environment = self._resolve_environment(run_id)
        if environment is None:
            logger.warning("agent: run no longer exists, skipping", extra={"run_id": str(run_id)})
            return

        state = self._begin(run_id, environment.owner_id, environment.registry, environment.sources)
        if state is None:
            logger.info("agent: run already finished, skipping", extra={"run_id": str(run_id)})
            return

        self._drive(state, environment.unusable)

    def resume(self, run_id: UUID) -> None:
        """Continue a run that paused for approval, once every proposal it was
        waiting on has been decided.

        Shares `_resolve_environment` with `run()` — and it has to, because the
        two must reach the same conclusion about the same run: a resumed run
        whose registry was rebuilt differently would continue a conversation
        whose tool list no longer matches the one recorded on `run_started`.
        """
        environment = self._resolve_environment(run_id)
        if environment is None:
            logger.warning("agent: run no longer exists, skipping", extra={"run_id": str(run_id)})
            return

        state = self._resume_begin(run_id, environment)
        if state is None:
            # Not resumable: still waiting on a decision, or already finished.
            # Both are normal — a decision on the first of two proposals queues a
            # resume that correctly finds work still pending.
            return

        self._drive(state, environment.unusable)

    def _resolve_environment(self, run_id: UUID) -> RunEnvironment | None:
        """Resolve a run's owner and tool registry. None when the run is gone.

        Resolved before any claim: building a user's clients can involve a
        credential round trip, which has no business inside a held transaction.
        """
        owner_id = self._resolve_owner(run_id)
        if owner_id is None:
            return None
        registry, sources, unusable = self._resolve_registry(owner_id)
        return RunEnvironment(
            owner_id=owner_id, registry=registry, sources=sources, unusable=unusable
        )

    def _resolve_registry(self, owner_id: UUID) -> tuple[Registry, Sources, NoUsableSources | None]:
        """This run's tools. `NoUsableSources` is carried rather than raised: the
        run should still start, so its failure has a trace saying what it tried."""
        if self._registry_for_user is None:
            return self._registry, self._sources, None
        try:
            registry, sources = self._registry_for_user(owner_id)
        except NoUsableSources as exc:
            return exc.registry, exc.sources, exc
        return registry, sources, None

    def _resolve_owner(self, run_id: UUID) -> UUID | None:
        """Read before the claim: the rows are immutable — the run and its
        conversation were inserted together at enqueue — so nothing is lost."""
        row = (
            AgentRun.objects.filter(id=run_id)
            .values_list("conversation__user_id", flat=True)
            .first()
        )
        return row

    def _begin(
        self, run_id: UUID, owner_id: UUID, registry: Registry, sources: Sources
    ) -> RunState | None:
        """Claim the run, load its conversation, and open the transcript.

        One transaction, so a run is either fully started or not started at all.
        """
        self._elapsed_from = time.monotonic()

        with transaction.atomic():
            # A conditional UPDATE, never a read-then-write: the database
            # decides which of two workers owns the run, and the loser sees zero.
            claimed = AgentRun.objects.filter(id=run_id, status__in=CLAIMABLE_STATUSES).update(
                status="running"
            )
            if not claimed:
                return None

            run = AgentRun.objects.get(id=run_id)
            state = RunState(
                run_id=run_id,
                conversation_id=run.conversation_id,
                owner_id=owner_id,
                provider=self._provider,
                registry=registry,
                sources=sources,
                started=self._now(),
                model=run.model or self._model,
            )

            # Ordered by (created_at, id): Django writes auto_now_add in Python,
            # so two rows in one transaction can share a timestamp.
            rows = list(
                Message.objects.filter(conversation_id=run.conversation_id).order_by(
                    "created_at", "id"
                )
            )
            state.messages = [
                llm.Message(role=_role(row.role), content=row.content) for row in rows
            ]

            # can_write comes off the registry, not from configuration: the
            # prompt must describe the tool list the model is actually sent.
            state.system = build_system_prompt(
                self._now().strftime("%Y-%m-%d"),
                state.registry.names(),
                state.sources,
                len(state.registry.write_names()) > 0,
            )

            append_event(
                run_id,
                RUN_STARTED,
                RunStartedPayload(
                    conversation_id=run.conversation_id,
                    query=run.query,
                    model=state.model,
                    max_iterations=self._max_iterations,
                    system_prompt=state.system,
                    tools=state.registry.names(),
                    sources=SourcesPayload(
                        mode=state.sources.mode, connected=list(state.sources.connected)
                    ),
                    history=[EventMessage(role=row.role, content=row.content) for row in rows],
                ),
            )
        return state

    def _resume_begin(self, run_id: UUID, environment: RunEnvironment) -> RunState | None:
        """Claim a paused run and rebuild its loop state from `run_events`.

        None when the run cannot be resumed: one of its proposals is still
        awaiting a human, or it is not in a resumable status.
        """
        self._elapsed_from = time.monotonic()

        with transaction.atomic():
            # Nothing resumes while any proposal is unfinished — awaiting a
            # decision, or approved and still being carried out. A run that
            # proposed two writes must not restart when the first is decided,
            # and must not restart while an approved email is still in flight:
            # the answer would say "approved, outcome unknown" where a second's
            # patience gets it "sent, here is the message id".
            unsettled = AgentAction.objects.filter(
                agent_run_id=run_id, status__in=UNSETTLED_STATUSES
            ).count()
            if unsettled:
                logger.info(
                    "agent: resume deferred, actions still unsettled",
                    extra={"run_id": str(run_id), "unsettled": unsettled},
                )
                return None

            claimed = AgentRun.objects.filter(id=run_id, status__in=RESUMABLE_STATUSES).update(
                status="running"
            )
            if not claimed:
                logger.info(
                    "agent: run is not awaiting approval, skipping resume",
                    extra={"run_id": str(run_id)},
                )
                return None

            run = AgentRun.objects.get(id=run_id)
            events = list(RunEvent.objects.filter(agent_run_id=run_id).order_by("seq"))
            # A transcript that cannot be rebuilt must fail loudly: continuing
            # from a partial conversation would have the model reason over a
            # history it never saw, and cite evidence it was never shown.
            system, messages = reconstruct_transcript(events)
            progress = replay_progress(events)

            state = RunState(
                run_id=run_id,
                conversation_id=run.conversation_id,
                owner_id=environment.owner_id,
                provider=self._provider,
                registry=environment.registry,
                sources=environment.sources,
                started=self._now(),
                model=run.model or self._model,
                messages=messages,
                system=system,
                checked=progress.checked,
                # The environment was reachable before the pause, so the
                # total-outage guard starts from a clean slate rather than
                # treating a resumed run as though nothing had ever succeeded.
                tool_successes=progress.tool_successes,
                iterations=progress.iterations,
                tool_calls=progress.tool_calls,
                input_tokens=progress.input_tokens,
                output_tokens=progress.output_tokens,
                reported=progress.reported,
            )

            rows = list(AgentAction.objects.filter(agent_run_id=run_id).order_by("proposed_at"))
            decisions, injection = decisions_to_report(rows, state.reported)
            if not decisions:
                # Every decision has already been fed back. This is a duplicate
                # resume; the claim cannot be released, so let the loop continue
                # and answer from the transcript it has.
                logger.warning(
                    "agent: resuming with no undelivered decisions",
                    extra={"run_id": str(run_id)},
                )
            state.resume_injection = injection
            append_event(
                run_id,
                RUN_RESUMED,
                RunResumedPayload(iteration=state.iterations, decisions=decisions),
            )
        return state

    def _drive(self, state: RunState, unusable: NoUsableSources | None = None) -> None:
        if unusable is not None:
            logger.error(
                "agent: run has no usable sources",
                extra={"run_id": str(state.run_id), "reason": str(unusable)},
            )
            self._fail(state, NO_USABLE_SOURCES_REASON)
            return

        # Resolved after the claim, so a keyless run is marked failed rather
        # than left pending. A permanent failure takes the normal fail path and
        # the task does NOT retry — the condition does not heal, and there is no
        # money to re-spend on it. Anything else propagates, because permanently
        # failing a valid-key run over a database blip would be misleading.
        if self._provider_for_user is not None:
            try:
                state.provider = self._provider_for_user(state.owner_id)
            except LLMKeyUnavailable as exc:
                logger.error(
                    "agent: run has no usable llm key",
                    extra={"run_id": str(state.run_id), "reason": str(exc)},
                )
                self._fail(state, LLM_KEY_REQUIRED_REASON)
                return

        try:
            answer, forced = self._investigate(state)
        except RunPaused:
            # Not a failure: the loop stopped because it needs a person.
            # Recording the pause and returning releases the worker, and a
            # decision queues a fresh task that rebuilds the loop from the log.
            self._pause(state)
            return
        except Exception as exc:
            reason = safe_reason(exc)
            logger.error("agent: run failed", extra={"run_id": str(state.run_id), "reason": reason})
            self._fail(state, reason)
            return

        # The citation pass runs between the investigation and the write-back.
        cited = self.cite(state, answer)

        try:
            self._complete(state, cited, forced)
        except Exception:
            # Drive the run terminal anyway: a row left `running` with no
            # finish time looks in-flight forever.
            logger.exception("agent: failed to persist answer", extra={"run_id": str(state.run_id)})
            self._fail(state, "failed to persist answer")

    # ---------------------------------------------------------- citations --

    def cite(self, state: RunState, draft: str) -> CitationOutcome:
        """Run the citation pass over a draft answer. Never raises.

        Every failure degrades to the uncited draft with a reason recorded on the
        outcome, because by this point the investigation has already spent a
        dozen paid calls to produce a usable answer.
        """
        # Captured as the rows load, so a failure after that point still reports
        # how much evidence the run actually had — reporting zero would say
        # "nothing was citable" about a run with a dozen sources.
        evidence_count = 0

        def uncited(reason: str) -> CitationOutcome:
            return CitationOutcome(answer=draft, skipped=reason, evidence_count=evidence_count)

        try:
            rows = list(Evidence.objects.filter(agent_run_id=state.run_id).order_by("seq"))
        except Exception:
            logger.exception(
                "agent: could not load evidence for citation pass",
                extra={"run_id": str(state.run_id)},
            )
            return uncited(SKIPPED_LOAD_FAILED)

        if not rows:
            # A run that answered from the conversation alone, or one whose every
            # tool call failed. Nothing to cite is legitimate, not an error.
            return uncited(SKIPPED_NO_EVIDENCE)

        evidence_count = len(rows)
        if len(rows) > MAX_EVIDENCE_IN_PROMPT:
            logger.info(
                "agent: truncating evidence list for citation pass",
                extra={
                    "run_id": str(state.run_id),
                    "total": len(rows),
                    "listed": MAX_EVIDENCE_IN_PROMPT,
                },
            )
            rows = rows[:MAX_EVIDENCE_IN_PROMPT]
            evidence_count = len(rows)

        try:
            response = self._generate_citations(state, draft, rows)
        except Exception as exc:
            logger.warning(
                "agent: citation pass failed, storing the uncited answer",
                extra={"run_id": str(state.run_id), "error": safe_reason(exc)},
            )
            return uncited(SKIPPED_CALL_FAILED)

        try:
            parsed = parse_citation_draft(response.text)
        except ValueError as exc:
            logger.warning(
                "agent: citation pass returned unparseable JSON, storing the uncited answer",
                extra={"run_id": str(state.run_id), "error": str(exc)},
            )
            return uncited(SKIPPED_UNPARSEABLE)

        if not parsed.answer_markdown.strip():
            logger.warning(
                "agent: citation pass returned an empty answer, storing the uncited draft",
                extra={"run_id": str(state.run_id)},
            )
            return uncited(SKIPPED_EMPTY_ANSWER)

        answer, resolved, dropped = apply_citations(parsed, len(rows))
        if dropped > 0:
            # The hallucinated-citation guard firing: the signal that the model is
            # inventing sources, which is the exact failure citations make visible.
            logger.warning(
                "agent: dropped citations that did not resolve to evidence",
                extra={
                    "run_id": str(state.run_id),
                    "dropped": dropped,
                    "kept": len(resolved),
                    "evidence": len(rows),
                },
            )

        by_seq = {row.seq: row.id for row in rows}
        outcome = CitationOutcome(answer=answer, dropped=dropped, evidence_count=len(rows))
        for item in resolved:
            row_id = by_seq.get(item.evidence_seq)
            if row_id is None:
                # Unreachable today — apply_citations range-checks against the
                # rows, which are numbered contiguously from 1. Logged because
                # the failure would be invisible: a rendered marker with no row.
                logger.error(
                    "agent: citation marker resolved to no evidence row",
                    extra={
                        "run_id": str(state.run_id),
                        "marker": item.marker,
                        "evidence_seq": item.evidence_seq,
                    },
                )
                continue
            outcome.citations.append(
                Citation(
                    marker=item.marker,
                    evidence_id=row_id,
                    evidence_seq=item.evidence_seq,
                    claim=item.claim,
                )
            )
        return outcome

    def _generate_citations(
        self, state: RunState, draft: str, rows: list[Evidence]
    ) -> llm.Response:
        """The structured provider call.

        The injected turns are appended to `state.messages` here and recorded on
        the `llm_call` event, exactly as `_generate` does: pause/resume rebuilds
        the transcript from those events, so a turn that entered the conversation
        unrecorded makes the replay diverge from what the model actually saw.

        The evidence list is fenced, and the stakes are higher than for a tool
        observation: this call's answer REPLACES the stored one, so text that
        talks the model into rewriting it changes what the user is shown while
        the trace still looks like a normal run.
        """
        injected = (
            llm.Message(role="assistant", content=draft),
            llm.Message(
                role="user",
                content=CITATION_INSTRUCTION
                + "\n\nEVIDENCE\n"
                + fence("evidence", "", "untrusted", render_evidence(rows)),
            ),
        )
        state.messages.extend(injected)

        request = llm.Request(model=state.model, system=state.system, messages=list(state.messages))
        start = time.monotonic()
        try:
            response = _bounded(
                lambda: state.llm().generate_structured(request, CITATION_SCHEMA),
                self._llm_timeout,
            )
        except Exception as exc:
            raise ProviderError("citation generation failed") from exc
        latency_ms = int((time.monotonic() - start) * 1000)

        state.input_tokens += response.input_tokens
        state.output_tokens += response.output_tokens
        self._record_llm_call(
            state,
            state.iterations,
            PURPOSE_ANSWER_CITATIONS,
            state.model,
            len(request.messages),
            response,
            latency_ms,
            injected,
        )
        return response

    # --------------------------------------------------------------- loop --

    def _investigate(self, state: RunState) -> tuple[str, bool]:
        """Returns the answer and whether the cap forced it."""
        definitions = state.registry.definitions()
        # A resumed run starts with the human's decisions sitting here, which is
        # how they enter both the transcript and that call's event payload — so
        # a later replay rebuilds a conversation in which the model WAS told.
        pending: list[llm.Message] = list(state.resume_injection)
        state.resume_injection = []
        # Tracked explicitly rather than inferred from len(pending): a resume and
        # a completeness check both open with an injected turn, and telling them
        # apart by that alone mislabels every resumed run.
        resuming = bool(pending)

        for iteration in range(state.iterations + 1, self._max_iterations + 1):
            state.iterations = iteration
            # Before the generation that would pay for an oversized transcript,
            # not after: the observations appended at the end of the previous
            # iteration are exactly what blow the budget.
            self._compact_if_needed(state, iteration)

            if resuming:
                purpose = PURPOSE_RESUME
            elif pending:
                purpose = PURPOSE_COMPLETENESS_CHECK
            else:
                purpose = PURPOSE_AGENT_LOOP
            response = self._generate(state, iteration, purpose, definitions, *pending)
            pending = []
            resuming = False

            if not response.tool_calls:
                if response.text.strip():
                    if not state.checked:
                        # Queued as injections, the draft included, or a replay
                        # loses the very answer the check was reviewing.
                        state.checked = True
                        pending = [
                            llm.Message(role="assistant", content=response.text),
                            llm.Message(role="user", content=COMPLETENESS_CHECK_INSTRUCTION),
                        ]
                        continue
                    return response.text, False
                # Spend another iteration rather than calling a transient
                # hiccup "hit the limit". The cap makes this safe from spinning.
                logger.warning(
                    "agent: model returned neither text nor tool calls",
                    extra={"run_id": str(state.run_id), "iteration": iteration},
                )
                continue

            # The assistant's own request goes in before the results: the
            # provider requires every tool message to answer a call it can see.
            state.messages.append(
                llm.Message(role="assistant", content=response.text, tool_calls=response.tool_calls)
            )

            for call in response.tool_calls:
                observation = self._run_tool(state, iteration, call)
                state.messages.append(
                    llm.Message(role="tool", content=observation, tool_call_id=call.id)
                )
                state.tool_calls += 1

                # After the failed call is durably recorded, so a failed run's
                # trace still shows exactly what was tried.
                if (
                    state.tool_successes == 0
                    and state.consecutive_tool_failures >= TOTAL_OUTAGE_THRESHOLD
                ):
                    raise ExternalSourcesUnreachable(
                        OUTAGE_MESSAGE.format(failures=state.consecutive_tool_failures)
                    )

            # Every tool call of the iteration is recorded before the pause is
            # considered, so a person deciding sees all of the writes this turn
            # proposed rather than the first one.
            if state.pending:
                raise RunPaused

        # The transcript is at its longest right here, so the guard gets one
        # more look before the forced call.
        self._compact_if_needed(state, state.iterations)

        # No tools attached, so it cannot keep investigating. Anything queued
        # goes FIRST: it is the state of the world, the instruction follows it.
        # For a resumed run that had already hit the cap when it paused, that
        # queued turn is the human's decisions — dropping them would produce an
        # answer written as though the writes were still awaiting approval.
        closing = [*pending, llm.Message(role="user", content=FORCED_ANSWER_INSTRUCTION)]
        response = self._generate(state, state.iterations, PURPOSE_FINAL_ANSWER, [], *closing)
        if not response.text.strip():
            raise RuntimeError("agent: model produced no answer")
        return response.text, True

    def _generate(
        self,
        state: RunState,
        iteration: int,
        purpose: str,
        definitions: list[llm.ToolDef],
        *injected: llm.Message,
    ) -> llm.Response:
        """The single place a turn enters both the transcript and the event log.

        Doing it in two places let a caller append without recording, or record
        without appending; either way a replay diverges from the real run.
        """
        model = self._utility_model if purpose == PURPOSE_TOOL_OUTPUT_SUMMARY else state.model
        state.messages.extend(injected)

        request = llm.Request(model=model, system=state.system, messages=list(state.messages))
        start = time.monotonic()
        try:
            if definitions:
                response = _bounded(
                    lambda: state.llm().generate_with_tools(request, definitions),
                    self._llm_timeout,
                )
            else:
                response = _bounded(lambda: state.llm().generate(request), self._llm_timeout)
        except Exception as exc:
            raise ProviderError(f"{purpose} generation failed") from exc
        latency_ms = int((time.monotonic() - start) * 1000)

        state.input_tokens += response.input_tokens
        state.output_tokens += response.output_tokens
        self._record_llm_call(
            state, iteration, purpose, model, len(request.messages), response, latency_ms, injected
        )
        return response

    def _summarize(self, state: RunState, iteration: int, purpose: str, overflow: str) -> str:
        """A provider call outside the run transcript: it compresses one piece of
        tool output and must not see the conversation."""
        request = llm.Request(
            model=self._utility_model,
            system=SUMMARIZE_INSTRUCTION,
            messages=[llm.Message(role="user", content=overflow)],
        )
        start = time.monotonic()
        try:
            response = _bounded(lambda: state.llm().generate(request), self._llm_timeout)
        except Exception as exc:
            raise ProviderError("summarize tool output failed") from exc
        latency_ms = int((time.monotonic() - start) * 1000)

        state.input_tokens += response.input_tokens
        state.output_tokens += response.output_tokens
        self._record_llm_call(
            state, iteration, purpose, self._utility_model, 1, response, latency_ms, ()
        )
        return response.text

    def _record_llm_call(
        self,
        state: RunState,
        iteration: int,
        purpose: str,
        model: str,
        message_count: int,
        response: llm.Response,
        latency_ms: int,
        injected: tuple[llm.Message, ...] | list[llm.Message],
    ) -> None:
        """One short transaction per unit of bookkeeping, never one spanning the
        run — a transaction held across an LLM call pins a pool connection."""
        payload = LLMCallPayload(
            purpose=purpose,
            model=model,
            iteration=iteration,
            injected_messages=(
                [EventMessage(role=m.role, content=m.content) for m in injected]
                if injected
                else None
            ),
            message_count=message_count,
            text=response.text,
            tool_calls=[
                to_event_tool_call(call.id, call.name, call.arguments)
                for call in response.tool_calls
            ],
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            latency_ms=latency_ms,
        )
        with transaction.atomic():
            _insert_llm_call(state.run_id, purpose, model, response, latency_ms)
            append_event(state.run_id, LLM_CALL, payload)

    # ---------------------------------------------------------- tool calls --

    def _run_tool(self, state: RunState, iteration: int, call: llm.ToolCall) -> str:
        """Resolve, validate and execute one call, returning the observation.

        Every failure path here produces an observation rather than raising; the
        raise is reserved for failing to *record* what happened.
        """
        start = time.monotonic()
        tool = state.registry.get(call.name)

        canonical = ""
        canonical_error: Exception | None = None
        try:
            canonical = canonical_json(call.arguments)
        except Exception as exc:
            canonical_error = exc

        with transaction.atomic():
            append_event(
                state.run_id,
                TOOL_CALL_STARTED,
                ToolCallStartedPayload(
                    iteration=iteration,
                    tool_call_id=call.id,
                    tool=call.name,
                    arguments=normalize_args(call.arguments),
                    canonical_arguments=canonical,
                ),
            )

        def finish(observation: str, status: str, error: str | None, outcome: ToolOutcome) -> str:
            latency_ms = int((time.monotonic() - start) * 1000)
            with transaction.atomic():
                append_event(
                    state.run_id,
                    TOOL_CALL_FINISHED,
                    ToolCallFinishedPayload(
                        iteration=iteration,
                        tool_call_id=call.id,
                        tool=call.name,
                        observation=observation,
                        raw_content_length=outcome.raw_length,
                        truncated=outcome.truncated,
                        summarized=outcome.summarized,
                        evidence_count=len(outcome.evidence),
                        evidence=_to_event_evidence(outcome.evidence),
                        status=status,
                        error=error,
                        cache_hit=outcome.cache_hit,
                        latency_ms=latency_ms,
                    ),
                )
                tool_call_id = _insert_tool_call(
                    state.run_id, call, observation, status, error, latency_ms, outcome
                )
                # One transaction for all three: they are three views of a single
                # fact, and a citation resolving to evidence the transcript never
                # mentions is worse than either being absent.
                record_evidence(state.run_id, tool_call_id, call.name, outcome.evidence)
            return observation

        if tool is None:
            # Listing the real ones turns a dead end into a correctable mistake.
            available = ", ".join(state.registry.names())
            return finish(
                f'Error: no tool named "{call.name}" exists. Available tools: {available}.',
                "error",
                "unknown tool",
                ToolOutcome(),
            )

        if canonical_error is not None:
            return finish(
                f"Error: the arguments were not valid JSON: {canonical_error}",
                "error",
                "invalid arguments",
                ToolOutcome(),
            )

        try:
            validate(tool.schema, call.arguments)
        except InvalidArgumentError as exc:
            # The validator's messages are written for the model to act on.
            return finish(f"Error: {exc}", "error", "invalid arguments", ToolOutcome())

        cache_key = f"{call.name}|{canonical}"
        cached = state.cache.get(cache_key)
        if cached is not None:
            # A cache hit is still a tool call: a row claiming zero evidence for
            # a call that handed the model three documents makes the trace lie.
            state.tool_successes += 1
            state.consecutive_tool_failures = 0
            return finish(
                cached.observation,
                "ok",
                None,
                ToolOutcome(
                    raw_length=len(cached.observation),
                    cache_hit=True,
                    evidence=cached.evidence,
                    summary=cached.summary,
                ),
            )

        try:
            result = self._execute_with_retry(tool, call.arguments)
        except Exception as exc:
            state.consecutive_tool_failures += 1
            logger.warning(
                "agent: tool execution failed",
                extra={"run_id": str(state.run_id), "tool": call.name, "error": str(exc)},
            )
            # Verbatim: Jira's own messages explain a bad JQL precisely enough
            # for the model to fix the query, and they carry no URL.
            return finish(f"Error: {exc}", "error", str(exc), ToolOutcome())

        state.tool_successes += 1
        state.consecutive_tool_failures = 0

        if result.proposal is not None:
            return self._finish_proposal(state, iteration, call, result, finish)

        observation, outcome = self._fit_to_context(state, iteration, result)
        # Fenced here rather than at the append site, so the stored observation
        # and the replayed one are byte-identical; the cache holds the same form.
        observation = fence_untrusted(tool.name, observation)
        state.cache[cache_key] = CachedResult(observation, outcome.evidence, outcome.summary)
        return finish(observation, "ok", None, outcome)

    def _finish_proposal(
        self,
        state: RunState,
        iteration: int,
        call: llm.ToolCall,
        result: Any,
        finish: Callable[[str, str, str | None, ToolOutcome], str],
    ) -> str:
        """Turn a write tool's result into an observation and, when a fresh
        proposal was recorded, add it to the set the run will pause on.

        Deliberately bypasses `_fit_to_context`: a proposal observation is a few
        hundred characters of this system's own instruction — "nothing has
        happened, a person is deciding, do not call this again" — and
        summarizing that away is the one truncation that could change what the
        model does next. It skips the dedupe cache for the same reason: the
        answer to "what happened to this proposal?" changes when a human
        decides, so a cached copy of the pre-decision reply is exactly the wrong
        thing to serve.
        """
        proposal = result.proposal
        outcome: ProposalOutcome = record_proposal(
            state.run_id, state.owner_id, iteration, call.id, call.name, proposal
        )

        if outcome.refused:
            # No row was created. Reported as an error status so the trace shows
            # the call achieved nothing, and as an observation the model can act
            # on rather than a failure that ends the run.
            return finish(
                fence_system(call.name, outcome.refused),
                "error",
                "write limit reached",
                ToolOutcome(raw_length=len(outcome.refused)),
            )
        if outcome.settled:
            return finish(
                fence_system(call.name, outcome.settled),
                "ok",
                None,
                ToolOutcome(raw_length=len(outcome.settled)),
            )
        if outcome.waiting and outcome.action_id is not None:
            state.pending.append(
                PausedAction(
                    action_id=outcome.action_id,
                    source=proposal.source,
                    action=proposal.action,
                    summary=proposal.summary,
                )
            )
            return finish(
                fence_system(call.name, result.content),
                "ok",
                None,
                ToolOutcome(raw_length=len(result.content)),
            )
        # Every outcome `record_proposal` can produce is handled above. Failing
        # loudly is the safer default for a branch whose mistake would be an
        # investigation that pauses on a proposal that may never have been
        # written, and never answers.
        raise RuntimeError(f"agent: recording the {call.name} proposal produced no outcome")

    def _execute_with_retry(self, tool: Any, args: str) -> Any:
        """At most two attempts, each under its own fresh timeout.

        A tool that timed out has usually hit a slow upstream, and giving the
        retry the leftovers of an expired budget would guarantee it fails too.
        """
        last: Exception | None = None
        for attempt in range(2):
            try:
                return self._execute_once(tool, args)
            except Exception as exc:
                last = exc
                if not is_retryable(exc):
                    raise
                if attempt == 0:
                    logger.info(
                        "agent: retrying tool after transient failure",
                        extra={"tool": tool.name, "error": str(exc)},
                    )
        raise last if last else RuntimeError("agent: tool produced neither a result nor an error")

    def _execute_once(self, tool: Any, args: str) -> Any:
        try:
            return _bounded(lambda: tool.execute(args), self._tool_timeout)
        except TimeoutError as exc:
            raise ToolTimeoutError(
                f"{tool.name} did not respond within {self._tool_timeout:.0f}s"
            ) from exc

    def _fit_to_context(
        self, state: RunState, iteration: int, result: Any
    ) -> tuple[str, ToolOutcome]:
        """Keep the head verbatim and summarize the overflow.

        A hard cut is actively misleading: a list sliced mid-line reads as
        complete, and the model concludes "there are 40" from the 40 it can see.
        """
        content: str = result.content
        outcome = ToolOutcome(
            raw_length=len(content), evidence=tuple(result.evidence), summary=content
        )
        if len(content) <= self._max_tool_content_chars:
            return content, outcome

        head_len = int(self._max_tool_content_chars * HEAD_FRACTION)
        head, overflow = content[:head_len], content[head_len:]
        outcome.truncated = True

        # Bound what the summarizer reads: a multi-hundred-KB overflow buys a
        # context-length rejection after a 90-second wait.
        dropped = 0
        if len(overflow) > MAX_SUMMARIZER_INPUT_CHARS:
            dropped = len(overflow) - MAX_SUMMARIZER_INPUT_CHARS
            overflow = overflow[:MAX_SUMMARIZER_INPUT_CHARS]

        summary = ""
        try:
            summary = self._summarize(state, iteration, PURPOSE_TOOL_OUTPUT_SUMMARY, overflow)
        except Exception as exc:
            logger.warning(
                "agent: tool output summarization failed, truncating instead",
                extra={"run_id": str(state.run_id), "error": str(exc)},
            )

        if not summary.strip():
            # Summarization is a nicety; losing it must not lose the run.
            return (
                f"{head}\n\n[truncated: {len(overflow)} further characters of this "
                "result were dropped]",
                outcome,
            )

        outcome.summarized = True
        if dropped:
            summary += (
                f"\n[a further {dropped} characters were too large to summarize and were dropped]"
            )
        # The utility model has been known to expand rather than compress.
        summary = summary[: self._max_tool_content_chars - head_len]
        return (
            f"{head}\n\n[the remaining {len(overflow)} characters of this result, "
            f"summarized]\n{summary}",
            outcome,
        )

    # ------------------------------------------------------------- pause --

    def _pause(self, state: RunState) -> None:
        """Record the pause, move the run to `awaiting_approval`, and return.

        Returning normally is the whole trick behind waiting without cost: the
        Celery task succeeds and the worker is released. No held connection, no
        sleeping worker, no iteration budget consumed — the run's state lives
        entirely in Postgres, and a decision arriving in a minute or in six
        hours queues a fresh task that rebuilds the loop from the event log.
        """
        waiting = list(state.pending)
        with transaction.atomic():
            # Bounded like the terminal write-back, and for the same reason: a
            # worker being shut down must still record the pause, or the run is
            # left `running` with nobody driving it and no way to tell.
            _bound_persist()
            append_event(
                state.run_id,
                RUN_PAUSED,
                RunPausedPayload(
                    iteration=state.iterations,
                    waiting=waiting,
                    iterations_used=state.iterations,
                    input_tokens=state.input_tokens,
                    output_tokens=state.output_tokens,
                ),
            )
            # finished_at stays NULL: the run is not finished, it is waiting.
            paused = AgentRun.objects.filter(id=state.run_id, status="running").update(
                status=RUN_STATUS_AWAITING_APPROVAL,
                input_tokens=state.input_tokens,
                output_tokens=state.output_tokens,
            )
        if not paused:
            # The run left `running` underneath us — a concurrent failure path.
            # The proposals stand and will expire; there is nothing to pause.
            logger.warning(
                "agent: run was not running when pausing", extra={"run_id": str(state.run_id)}
            )
            return
        logger.info(
            "agent: run paused for approval",
            extra={
                "run_id": str(state.run_id),
                "iteration": state.iterations,
                "actions": len(waiting),
            },
        )

    # -------------------------------------------------------- compaction --

    def _compact_if_needed(self, state: RunState, iteration: int) -> None:
        """Bring the transcript back under the context token budget by replacing
        the oldest tool observations with utility-model summaries.

        Recorded as a `context_compaction` event carrying the full replacement
        text per tool call, so the replay is a verbatim substitution: the replay
        invariant survives the transcript being edited in place.
        """
        before = estimate_tokens(state.system, state.messages)
        if before <= self._context_token_budget:
            return
        target = self._context_token_budget - self._context_token_budget // COMPACT_HEADROOM_DIVISOR

        candidates = [
            index
            for index, message in enumerate(state.messages)
            if message.role == "tool" and not state.compacted.get(message.tool_call_id)
        ]
        # The newest observations are what the model is actively reasoning about.
        candidates = (
            candidates[:-KEEP_RECENT_TOOL_MESSAGES]
            if len(candidates) > KEEP_RECENT_TOOL_MESSAGES
            else []
        )

        estimate = before
        entries: list[ContextCompactionEntry] = []
        for index in candidates:
            if estimate <= target:
                break
            message = state.messages[index]
            original_chars = len(message.content)
            if original_chars < COMPACT_MIN_CHARS:
                continue

            summary = ""
            try:
                summary = self._summarize(
                    state,
                    iteration,
                    PURPOSE_CONTEXT_COMPACTION,
                    message.content[:MAX_SUMMARIZER_INPUT_CHARS],
                )
            except Exception as exc:
                logger.warning(
                    "agent: compaction summarization failed, hard-cutting instead",
                    extra={"run_id": str(state.run_id), "error": safe_reason(exc)},
                )
            if not summary.strip():
                # The guard must keep working exactly when the provider is
                # degraded, so the fallback is a deterministic hard cut. Replay
                # is unaffected: the event carries the replacement verbatim
                # either way.
                summary = (
                    message.content[:COMPACT_FALLBACK_CHARS]
                    + "\n[…the rest of this result was dropped during compaction]"
                )

            # Re-fenced as untrusted — the summary is derived from third-party
            # text — with the marker line first inside the fence so the model
            # knows this observation is lossy.
            replacement = fence(
                "tool_result",
                ' compacted="true"',
                "untrusted",
                f"[compacted: summary of an earlier tool result, {original_chars} chars original]"
                f"\n{summary}",
            )
            state.messages[index] = llm.Message(
                role="tool", content=replacement, tool_call_id=message.tool_call_id
            )
            state.compacted[message.tool_call_id] = True
            entries.append(
                ContextCompactionEntry(
                    tool_call_id=message.tool_call_id,
                    content=replacement,
                    original_chars=original_chars,
                )
            )
            estimate = estimate_tokens(state.system, state.messages)

        if not entries:
            # Everything is recent, small, or already compacted. Carry on; the
            # iteration cap still bounds the run.
            logger.warning(
                "agent: transcript over context budget but nothing compactable",
                extra={
                    "run_id": str(state.run_id),
                    "estimated_tokens": before,
                    "budget": self._context_token_budget,
                },
            )
            return

        after = estimate_tokens(state.system, state.messages)
        with transaction.atomic():
            append_event(
                state.run_id,
                CONTEXT_COMPACTION,
                ContextCompactionPayload(
                    iteration=iteration,
                    tokens_before=before,
                    tokens_after=after,
                    budget=self._context_token_budget,
                    compactions=entries,
                ),
            )
        logger.info(
            "agent: compacted transcript",
            extra={
                "run_id": str(state.run_id),
                "compacted": len(entries),
                "tokens_before": before,
                "tokens_after": after,
            },
        )

    # ---------------------------------------------------------- terminal --

    def _complete(self, state: RunState, cited: CitationOutcome, forced: bool) -> None:
        answer = cited.answer
        now = self._now()
        latency_ms = self._elapsed_ms()
        with transaction.atomic():
            _bound_persist()
            # The message→run link is what lets the frontend resolve this
            # answer's markers through the run's trace later.
            Message.objects.create(
                conversation_id=state.conversation_id,
                role="assistant",
                content=answer,
                agent_run_id=state.run_id,
            )
            self._record_citations(state, cited)
            append_event(
                state.run_id,
                ANSWER,
                AnswerPayload(answer=answer, iterations=state.iterations, forced=forced),
            )
            append_event(
                state.run_id,
                RUN_FINISHED,
                RunFinishedPayload(
                    iterations=state.iterations,
                    tool_calls=state.tool_calls,
                    input_tokens=state.input_tokens,
                    output_tokens=state.output_tokens,
                    latency_ms=latency_ms,
                ),
            )
            AgentRun.objects.filter(id=state.run_id).update(
                status="completed",
                answer=answer,
                latency_ms=latency_ms,
                input_tokens=state.input_tokens,
                output_tokens=state.output_tokens,
                finished_at=now,
            )
            # Touched explicitly: `auto_now` only fires on a save of that model,
            # and the conversation list is ordered by this column.
            Conversation.objects.filter(id=state.conversation_id).update(updated_at=now)

    def _record_citations(self, state: RunState, cited: CitationOutcome) -> None:
        """Persist the citation rows and the `citations` event.

        Shares `_complete`'s transaction: the answer text carries [n] markers,
        and a marker whose row was never written points at nothing.
        """
        for item in cited.citations:
            CitationRow.objects.create(
                agent_run_id=state.run_id,
                evidence_id=item.evidence_id,
                marker=item.marker,
                claim_text=item.claim or None,
            )
        append_event(
            state.run_id,
            CITATIONS,
            CitationsPayload(
                citations=[
                    EventCitation(
                        marker=item.marker,
                        evidence_id=item.evidence_id,
                        evidence_seq=item.evidence_seq,
                        claim=item.claim,
                    )
                    for item in cited.citations
                ],
                dropped=cited.dropped,
                evidence_count=cited.evidence_count,
                # Absent when the pass ran normally: "the run gathered no
                # evidence" and "the citation call timed out" look identical
                # from the outside, and only one of them is a problem.
                skipped=cited.skipped or None,
            ),
        )

    def _fail(self, state: RunState, reason: str) -> None:
        """`reason` must already be safe to persist: it is written to the error
        column and into the transcript the trace panel renders."""
        latency_ms = self._elapsed_ms()
        with transaction.atomic():
            _bound_persist()
            AgentRun.objects.filter(id=state.run_id).update(
                status="failed",
                error=reason,
                latency_ms=latency_ms,
                finished_at=self._now(),
            )
            append_event(
                state.run_id,
                RUN_FAILED,
                RunFailedPayload(error=reason, iterations=state.iterations, latency_ms=latency_ms),
            )

    def _elapsed_ms(self) -> int:
        return int((time.monotonic() - self._elapsed_from) * 1000)


def estimate_tokens(system: str, messages: Sequence[llm.Message]) -> int:
    """Approximate a transcript's size at the usual chars-per-token rule of thumb.

    Counts the system prompt, every message's content, and tool-call arguments,
    which are re-sent on every iteration just like content. Deliberately pure, so
    the guard built on it is deterministic and testable with no provider — and
    used instead of the provider's reported `input_tokens`, which lags one turn
    and so excludes exactly the observations just appended.
    """
    chars = len(system)
    for message in messages:
        chars += len(message.content)
        for call in message.tool_calls:
            chars += len(call.name) + len(call.arguments)
    return chars // ESTIMATE_CHARS_PER_TOKEN


def _bounded[T](work: Callable[[], T], timeout: float) -> T:
    """Run `work` on its own thread so the wait is bounded, raising TimeoutError.

    Python has no cancellation, so an abandoned call keeps running; the client's
    own request timeout is what eventually stops it.
    """
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cortex-agent")
    try:
        return executor.submit(work).result(timeout=timeout)
    except FutureTimeoutError as exc:
        raise TimeoutError(f"did not complete within {timeout:.0f}s") from exc
    finally:
        executor.shutdown(wait=False, cancel_futures=True)


def _bound_persist() -> None:
    """Bound the terminal write-back, so a shutdown cannot leave a run stuck
    `running` — indistinguishable from one still in flight, forever."""
    with connection.cursor() as cursor:
        cursor.execute(
            "SELECT set_config('statement_timeout', %s, true)", [str(PERSIST_TIMEOUT_MS)]
        )


def _role(role: str) -> llm.Role:
    return "assistant" if role == "assistant" else "user"


def _to_event_evidence(items: tuple[EvidenceItem, ...]) -> list[EventEvidence] | None:
    if not items:
        return None
    return [
        EventEvidence(
            source=item.source,
            external_id=item.external_id,
            title=item.title,
            url=item.url,
            snippet=item.snippet,
            timestamp=item.timestamp.isoformat() if item.timestamp else None,
        )
        for item in items
    ]


def _insert_llm_call(
    run_id: UUID, purpose: str, model: str, response: llm.Response, latency_ms: int
) -> None:
    with connection.cursor() as cursor:
        cursor.execute(
            """
            INSERT INTO llm_calls
                (id, agent_run_id, purpose, model, input_tokens, output_tokens,
                 latency_ms, created_at)
            VALUES (%s, %s, %s, %s, %s, %s, %s, now())
            """,
            [
                uuid.uuid4(),
                run_id,
                purpose,
                model,
                response.input_tokens,
                response.output_tokens,
                latency_ms,
            ],
        )


def _insert_tool_call(
    run_id: UUID,
    call: llm.ToolCall,
    observation: str,
    status: str,
    error: str | None,
    latency_ms: int,
    outcome: ToolOutcome,
) -> UUID:
    """The queryable projection of what the transcript already records.

    `seq` is computed inside the INSERT for the same reason the event one is: a
    resumed run has to continue rather than collide.
    """
    summary = snippet(outcome.summary or observation) or None
    call_id = uuid.uuid4()
    with connection.cursor() as cursor:
        cursor.execute(
            """
            INSERT INTO tool_calls
                (id, agent_run_id, seq, tool_name, arguments, result_summary,
                 evidence_count, latency_ms, status, error, created_at)
            SELECT %s, %s, coalesce(max(seq), 0) + 1, %s, %s::jsonb, %s, %s, %s, %s, %s, now()
            FROM tool_calls WHERE agent_run_id = %s
            """,
            [
                call_id,
                run_id,
                call.name,
                json.dumps(normalize_args(call.arguments)),
                summary,
                len(outcome.evidence),
                latency_ms,
                status,
                error,
                run_id,
            ],
        )
    return call_id


def run_agent(
    run_id: UUID,
    provider: Provider | None = None,
    registry: Registry | None = None,
    *,
    provider_for_user: Callable[[UUID], Provider] | None = None,
    registry_for_user: Callable[[UUID], tuple[Registry, Sources]] | None = None,
) -> None:
    """Execute one queued agent run. The entry point the Celery task calls.

    The factories are the bring-your-own-key path: with them every run answers
    on its owner's key and their own connected sources. Without them — evals,
    tests, management commands — every run uses the configured provider and the
    demo workspace.
    """
    if provider is None and provider_for_user is None:
        provider = build_provider()
    if registry is None and registry_for_user is None:
        registry = _demo_registry()
    Orchestrator(
        provider=provider,
        registry=registry,
        provider_for_user=provider_for_user,
        registry_for_user=registry_for_user,
    ).run(run_id)


def resume_agent(
    run_id: UUID,
    provider: Provider | None = None,
    registry: Registry | None = None,
    *,
    provider_for_user: Callable[[UUID], Provider] | None = None,
    registry_for_user: Callable[[UUID], tuple[Registry, Sources]] | None = None,
) -> None:
    """Continue a paused run whose proposals have all been decided.

    The same factories as `run_agent`, and necessarily so: a resumed run whose
    registry was rebuilt differently would continue a conversation whose tool
    list no longer matches the one recorded on `run_started`.
    """
    if provider is None and provider_for_user is None:
        provider = build_provider()
    if registry is None and registry_for_user is None:
        registry = _demo_registry()
    Orchestrator(
        provider=provider,
        registry=registry,
        provider_for_user=provider_for_user,
        registry_for_user=registry_for_user,
    ).resume(run_id)


def _demo_registry() -> Registry:
    """Imported lazily so the API process, which never runs a tool, does not
    pull every upstream client into its import graph."""
    from cortex.tools.registry import build_demo_registry

    return build_demo_registry()
