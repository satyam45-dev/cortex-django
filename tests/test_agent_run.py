"""The agent run task and the pending-run reaper.

Driven with a scripted provider, an empty registry and no broker at all — the
loop's own behaviour is asserted elsewhere; these prove the wiring.
"""

from __future__ import annotations

import uuid
from datetime import timedelta
from types import SimpleNamespace

import pytest
from django.test import Client
from django.utils import timezone

from cortex.agent import run_agent
from cortex.agent.prompt import Sources
from cortex.llm import FakeProvider, ProviderStep
from cortex.models import AgentRun, Conversation, LLMCall, Message, User
from cortex.tasks.runs import REAPED_ERROR, agent_run, reap_pending_runs
from cortex.tools import Registry

pytestmark = pytest.mark.django_db


def conversation_with_question(owner: User, question: str = "why is ATLAS-145 open?") -> AgentRun:
    conversation = Conversation.objects.create(user=owner, title=question)
    Message.objects.create(conversation=conversation, role="user", content=question)
    return AgentRun.objects.create(
        conversation=conversation, query=question, status="pending", model="gpt-4o"
    )


def answer_twice(text: str, **first: int) -> FakeProvider:
    """The first text response is always sent back through the completeness
    check before it is accepted, so every answered run scripts two turns."""
    return FakeProvider(
        ProviderStep(kind="plain", text=text, **first),
        ProviderStep(kind="plain", text=text),
    )


# ------------------------------------------------------------- happy path --


def test_a_run_records_the_answer_the_call_and_the_totals(user: User) -> None:
    run = conversation_with_question(user)
    provider = answer_twice("It is blocked on the vendor.", input_tokens=21, output_tokens=9)

    run_agent(run.id, provider, Registry())

    run.refresh_from_db()
    assert run.status == "completed"
    assert run.answer == "It is blocked on the vendor."
    assert run.error is None
    assert run.input_tokens == 21
    assert run.output_tokens == 9
    assert run.latency_ms is not None
    assert run.finished_at is not None

    answer = Message.objects.get(role="assistant")
    assert answer.content == "It is blocked on the vendor."
    # Set here and not later: it is what lets the frontend resolve this answer's
    # [n] markers through the run's trace once the live stream is long gone.
    assert answer.agent_run_id == run.id

    purposes = list(LLMCall.objects.filter(agent_run=run).values_list("purpose", flat=True))
    assert purposes == ["agent_loop", "completeness_check"]
    assert LLMCall.objects.filter(agent_run=run).first().model == "gpt-4o"

    assert provider.remaining == 0


def test_the_conversation_is_touched_so_it_sorts_to_the_top(user: User) -> None:
    """`auto_now` only fires on a save of that model, and the conversation list
    is ordered by this column — so the answer landing would otherwise leave the
    conversation where it was."""
    run = conversation_with_question(user)
    before = Conversation.objects.get(id=run.conversation_id).updated_at

    run_agent(run.id, answer_twice("answer"), Registry())

    after = Conversation.objects.get(id=run.conversation_id).updated_at
    assert after > before


def test_the_model_is_sent_the_question_and_the_system_prompt(user: User) -> None:
    """The user's question is already the last row: the chat handler inserted it
    in the same transaction that queued this run."""
    run = conversation_with_question(user, "what changed last week?")
    provider = answer_twice("answer")

    run_agent(run.id, provider, Registry())

    call = provider.calls[0]
    assert call.model == "gpt-4o"
    assert call.system
    assert [(m.role, m.content) for m in call.messages] == [("user", "what changed last week?")]


def test_a_later_turn_replays_the_whole_conversation(user: User) -> None:
    run = conversation_with_question(user, "first question")
    run_agent(run.id, answer_twice("first answer"), Registry())

    second = AgentRun.objects.create(
        conversation_id=run.conversation_id, query="follow up", status="pending", model="gpt-4o"
    )
    Message.objects.create(conversation_id=run.conversation_id, role="user", content="follow up")
    provider = answer_twice("second answer")

    run_agent(second.id, provider, Registry())

    assert [(m.role, m.content) for m in provider.calls[0].messages] == [
        ("user", "first question"),
        ("assistant", "first answer"),
        ("user", "follow up"),
    ]


# ---------------------------------------------------------------- failures --


def test_a_provider_failure_is_recorded_and_does_not_raise(user: User) -> None:
    """Retrying would spend money again to reach the same place, so an ordinary
    provider failure is written as `failed` and the task returns normally. It
    raises only when the failure could not be *recorded*."""
    import httpx2
    import openai

    run = conversation_with_question(user)
    request = httpx2.Request("POST", "https://proxy.internal/v1?api-key=sk-live-SECRET")
    status_error = openai.APIStatusError(
        "Error code: 401 - Incorrect API key sk-li***ET99 (url https://proxy.internal/v1)",
        response=httpx2.Response(401, request=request, text="Incorrect API key sk-li***ET99"),
        body={"type": "invalid_request_error", "code": "invalid_api_key"},
    )
    provider = FakeProvider(ProviderStep(error=status_error))

    run_agent(run.id, provider, Registry())

    run.refresh_from_db()
    assert run.status == "failed"
    assert run.error == (
        "llm provider returned HTTP 401, type=invalid_request_error, code=invalid_api_key"
    )
    # The whole point of classifying it: neither the endpoint nor the upstream
    # body may reach a column the trace panel renders.
    assert "proxy.internal" not in (run.error or "")
    assert "sk-li***ET99" not in (run.error or "")
    assert run.finished_at is not None
    assert Message.objects.filter(role="assistant").count() == 0
    assert LLMCall.objects.count() == 0


# ------------------------------------------------------------------ claim --


def test_a_completed_run_is_not_started_a_second_time(user: User) -> None:
    """The claim is a conditional UPDATE, so a retried task or a duplicate
    enqueue matches zero rows and returns rather than answering twice."""
    run = conversation_with_question(user)
    run_agent(run.id, answer_twice("the answer"), Registry())

    # An empty script: any provider call at all here is a failure.
    run_agent(run.id, FakeProvider(), Registry())

    run.refresh_from_db()
    assert run.status == "completed"
    assert run.answer == "the answer"
    assert Message.objects.filter(role="assistant").count() == 1
    assert LLMCall.objects.count() == 2


def test_a_run_left_running_by_a_killed_worker_can_be_reclaimed(user: User) -> None:
    """`running` is admitted alongside `pending` on purpose: a task re-delivered
    after its worker was killed has to be able to pick the run back up, or the
    run sits `running` forever."""
    run = conversation_with_question(user)
    AgentRun.objects.filter(id=run.id).update(status="running")

    run_agent(run.id, answer_twice("answer"), Registry())

    run.refresh_from_db()
    assert run.status == "completed"


def test_a_missing_run_is_a_no_op(db: None) -> None:
    run_agent(uuid.uuid4(), FakeProvider(), Registry())


# ------------------------------------------------------------------- task --


def test_the_celery_task_drives_the_orchestrator(
    user: User, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The task is thin on purpose. This asserts the wiring — the id is parsed,
    and the run is billed to its owner's key — and nothing about the loop."""
    run = conversation_with_question(user)
    provider = answer_twice("answer from the task")
    # The worker is the process that runs on real credentials, so this is where
    # the per-user factory is wired in.
    monkeypatch.setattr("cortex.tasks.runs.provider_for_user", lambda _: provider)
    # The registry factory reads live credentials out of the environment; the
    # task test is about the id reaching the loop, not about the tools.
    monkeypatch.setattr(
        "cortex.tasks.runs.build_registry_builder",
        lambda: SimpleNamespace(for_user=lambda _: (Registry(), Sources())),
    )

    agent_run.apply(args=[str(run.id)]).get()

    run.refresh_from_db()
    assert run.status == "completed"
    assert run.answer == "answer from the task"


# ----------------------------------------------------------------- reaper --


def test_the_reaper_fails_only_stale_pending_runs(user: User) -> None:
    """The reaper exists solely because Celery lost the transactional enqueue:
    a process death between COMMIT and the broker call leaves a `pending` run
    nothing will ever pick up."""
    conversation = Conversation.objects.create(user=user, title="t")

    def make(status: str, age: timedelta) -> AgentRun:
        run = AgentRun.objects.create(conversation=conversation, query="q", status=status)
        AgentRun.objects.filter(id=run.id).update(created_at=timezone.now() - age)
        return run

    stale = make("pending", timedelta(minutes=30))
    fresh = make("pending", timedelta(seconds=5))
    running = make("running", timedelta(minutes=30))
    completed = make("completed", timedelta(minutes=30))

    reaped = reap_pending_runs()

    assert reaped == 1
    stale.refresh_from_db()
    assert stale.status == "failed"
    # User-facing and actionable: this question would otherwise hang forever,
    # and a visible error beats a spinner.
    assert stale.error == REAPED_ERROR
    assert stale.finished_at is not None

    for untouched, expected in ((fresh, "pending"), (running, "running"), (completed, "completed")):
        untouched.refresh_from_db()
        assert untouched.status == expected
        assert untouched.error is None


def test_a_reaped_run_is_visible_through_the_polling_endpoint(
    user: User, api_client: Client
) -> None:
    """The recovery is only worth anything if the person waiting sees it."""
    conversation = Conversation.objects.create(user=user, title="t")
    run = AgentRun.objects.create(conversation=conversation, query="q", status="pending")
    AgentRun.objects.filter(id=run.id).update(created_at=timezone.now() - timedelta(hours=1))

    reap_pending_runs()

    body = api_client.get(f"/api/runs/{run.id}").json()
    assert body["status"] == "failed"
    assert body["error"] == REAPED_ERROR
    assert body["answer"] is None
