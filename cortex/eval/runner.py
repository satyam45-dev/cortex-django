"""Running the cases through the real agent, and grading what they produced.

The orchestrator is driven directly rather than through Celery: queue semantics
are not what an eval measures, and the graded artefact — the run, its evidence,
its citations and its tool calls — is identical either way.

Runs are created as a dedicated eval user against the demo registry and the
server's own key: an eval is a server-initiated operation, so it never bills a
user's key and its conversations never appear in anybody's list.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from uuid import UUID

from django.conf import settings
from django.db import connections, transaction

from cortex.agent.orchestrator import Orchestrator
from cortex.agent.transcript import reconstruct_transcript
from cortex.eval.cases import Case
from cortex.eval.grade import (
    METRIC_CITATION_SOURCES,
    METRIC_CITATION_SUPPORT,
    METRIC_CORRECTNESS,
    METRIC_EFFICIENCY,
    METRIC_FAITHFULNESS,
    METRIC_NAMES,
    MetricResult,
    grade_efficiency,
    grade_source_overlap,
)
from cortex.eval.judge import Grader
from cortex.eval.report import CaseResult
from cortex.models import (
    AgentRun,
    Citation,
    Conversation,
    Evidence,
    Message,
    RunEvent,
    ToolCall,
    User,
)

logger = logging.getLogger(__name__)

# Eval traffic gets its own user, so eval conversations never appear in the dev
# user's conversation list in the UI.
EVAL_USER_EMAIL = "eval@cortex.local"

DEFAULT_CONCURRENCY = 4


@dataclass
class Runner:
    """Executes eval cases through the real agent."""

    orchestrator: Orchestrator
    grader: Grader
    model: str
    concurrency: int = DEFAULT_CONCURRENCY
    user_email: str = EVAL_USER_EMAIL

    def run(self, cases: list[Case]) -> list[CaseResult]:
        """Every case, graded. Results come back sorted by case id so the output
        is deterministic regardless of scheduling."""
        workers = max(1, self.concurrency)
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="cortex-eval") as pool:
            collected = list(pool.map(self._run_case_isolated, cases))
        for result in collected:
            logger.info(
                "eval: case graded",
                extra={
                    "case": result.case_id,
                    "status": result.status,
                    "tool_calls": result.tool_calls,
                },
            )
        return sorted(collected, key=lambda result: result.case_id)

    def _run_case_isolated(self, case: Case) -> CaseResult:
        """One case on its own database connection, closed afterwards: a worker
        thread that leaves one open holds a pool slot for the whole run."""
        try:
            return self.run_case(case)
        finally:
            connections.close_all()

    def run_case(self, case: Case) -> CaseResult:
        """One case end to end: create the rows, execute the agent, read the
        outcome back, grade it."""
        result = CaseResult(case_id=case.id, category=case.category)
        try:
            run_id = self._setup(case)
        except Exception as exc:
            logger.exception("eval: case setup failed", extra={"case": case.id})
            result.harness_error = f"setup: {exc}"
            return result
        result.run_id = run_id

        try:
            # The same call the Celery worker makes. It returns an error only
            # when the outcome could not be recorded; an ordinary failure is
            # already on the row and is graded below like any other outcome.
            self.orchestrator.run(run_id)
        except Exception as exc:
            logger.exception("eval: agent run unrecordable", extra={"case": case.id})
            result.harness_error = f"run: {exc}"
            return result

        try:
            self._read_back(result, run_id)
        except Exception as exc:
            logger.exception("eval: reading a run back failed", extra={"case": case.id})
            result.harness_error = f"read back: {exc}"
            return result

        evidence = list(Evidence.objects.filter(agent_run_id=run_id).order_by("seq"))
        citations = list(Citation.objects.filter(agent_run_id=run_id).select_related("evidence"))
        observations = self._observations(run_id)

        if result.status != "completed" or not result.answer:
            # A failed run answered nothing: every metric fails, carrying the
            # run's own error so the JSONL says why.
            detail = f"run failed: {result.run_error}"
            result.metrics = {
                metric: MetricResult(passed=False, detail=detail) for metric in METRIC_NAMES
            }
            return result

        result.metrics[METRIC_CORRECTNESS] = self.grader.correctness(case, result.answer)
        result.metrics[METRIC_FAITHFULNESS] = self.grader.faithfulness(
            case, result.answer, evidence, observations
        )
        result.metrics[METRIC_CITATION_SUPPORT] = self.grader.citation_support(
            result.answer, citations
        )
        result.metrics[METRIC_CITATION_SOURCES] = grade_source_overlap(case, evidence)
        result.metrics[METRIC_EFFICIENCY] = grade_efficiency(case, result.tool_calls)
        return result

    def _read_back(self, result: CaseResult, run_id: UUID) -> None:
        run = AgentRun.objects.get(id=run_id)
        result.status = run.status
        result.answer = run.answer or ""
        result.run_error = run.error or ""
        result.latency_ms = run.latency_ms or 0
        result.input_tokens = run.input_tokens or 0
        result.output_tokens = run.output_tokens or 0
        result.tool_calls = ToolCall.objects.filter(agent_run_id=run_id).count()

    def _observations(self, run_id: UUID) -> list[str]:
        """What the model actually read, rebuilt from the run's own event log —
        the same replay pause/resume relies on.

        The faithfulness judge grades against these rather than only the
        ~300-character evidence snippets, which systematically under-represent
        what the agent saw.
        """
        events = list(RunEvent.objects.filter(agent_run_id=run_id).order_by("seq"))
        _, messages = reconstruct_transcript(events)
        return [message.content for message in messages if message.role == "tool"]

    def _setup(self, case: Case) -> UUID:
        """The rows one agent run needs, in one transaction — the chat handler's
        work minus the queue.

        A fresh conversation per case is the isolation: the loop loads history
        by conversation, so each run's transcript starts with exactly its own
        question and parallel cases share nothing but the pool.
        """
        with transaction.atomic():
            user, _ = User.objects.get_or_create(email=self.user_email)
            conversation = Conversation.objects.create(user=user, title=f"eval: {case.id}")
            Message.objects.create(conversation=conversation, role="user", content=case.question)
            run = AgentRun.objects.create(
                conversation=conversation,
                query=case.question,
                status="pending",
                model=self.model or str(settings.LLM_MODEL),
            )
        return run.id
