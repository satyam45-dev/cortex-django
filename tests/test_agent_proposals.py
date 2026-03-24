"""Proposing a write, refusing one, and pausing on it.

The loop's side of the approval gate: a write tool's result becomes a proposal
row, an `action_proposed` event and a `run_paused` — and the task returns without
raising, which is what releases the worker.
"""

from __future__ import annotations

import json
from datetime import timedelta
from typing import Any

import pytest
from django.utils import timezone

from cortex.actions import idempotency_key
from cortex.agent.events import ACTION_PROPOSED, RUN_PAUSED, TOOL_CALL_FINISHED
from cortex.agent.orchestrator import Orchestrator
from cortex.llm import FakeProvider, ProviderStep, ToolCall
from cortex.models import AgentAction, AgentRun, Conversation, Message, RunEvent, User
from cortex.tools import Registry
from cortex.tools.write import Writer
from tests.stubtools import StubTool, StubWriteTool

pytestmark = pytest.mark.django_db


def a_run(user: User, question: str = "reply to the provider") -> AgentRun:
    conversation = Conversation.objects.create(user=user, title=question)
    Message.objects.create(conversation=conversation, role="user", content=question)
    return AgentRun.objects.create(
        conversation=conversation, query=question, status="pending", model="gpt-4o"
    )


def drive(run: AgentRun, provider: FakeProvider, *tools: Any, **kwargs: Any) -> None:
    Orchestrator(
        provider=provider,
        registry=Registry(*tools),
        model="gpt-4o",
        utility_model="gpt-4o-mini",
        **kwargs,
    ).run(run.id)


def calls(*requests: tuple[str, str, str]) -> tuple[ToolCall, ...]:
    return tuple(ToolCall(id=i, name=n, arguments=a) for i, n, a in requests)


def payloads(run: AgentRun, event_type: str) -> list[dict[str, Any]]:
    return [
        event.payload
        for event in RunEvent.objects.filter(agent_run=run, type=event_type).order_by("seq")
    ]


def event_types(run: AgentRun) -> list[str]:
    return list(
        RunEvent.objects.filter(agent_run=run).order_by("seq").values_list("type", flat=True)
    )


def answers(text: str) -> list[ProviderStep]:
    return [ProviderStep(kind="tools", text=text), ProviderStep(kind="tools", text=text)]


# ---------------------------------------------------------------- pausing --


def test_a_proposed_write_pauses_the_run_and_releases_the_worker(user: User) -> None:
    run = a_run(user)
    tool = StubWriteTool()
    provider = FakeProvider(
        ProviderStep(kind="tools", tool_calls=calls(("c1", "stub_write_tool", "{}")))
    )

    # Returns rather than raising: that is what lets the Celery task succeed and
    # the worker go back to the pool while a person takes hours to decide.
    drive(run, provider, tool)

    run.refresh_from_db()
    assert run.status == "awaiting_approval"
    # The run is not finished, it is waiting.
    assert run.finished_at is None
    types = event_types(run)
    # The row and the event announcing it land together, before the tool call is
    # finished; the pause closes the run's timeline.
    assert types[-3:] == [ACTION_PROPOSED, TOOL_CALL_FINISHED, RUN_PAUSED]

    action = AgentAction.objects.get(agent_run=run)
    assert action.status == "pending"
    assert action.user_id == user.id
    assert action.executed_at is None

    proposed = payloads(run, ACTION_PROPOSED)[0]
    assert proposed["action_id"] == str(action.id)
    assert proposed["tool_call_id"] == "c1"
    assert proposed["payload"] == {"to": ["a@y.test"], "subject": "Hi"}

    paused = payloads(run, RUN_PAUSED)[0]
    assert paused["waiting"] == [
        {
            "action_id": str(action.id),
            "source": "gmail",
            "action": "gmail.send",
            "summary": tool._summary,
        }
    ]


def test_the_proposal_observation_is_fenced_as_cortex_not_untrusted(user: User) -> None:
    """The one tool result that is not third-party text: the model is meant to
    act on it and stop."""
    run = a_run(user)
    provider = FakeProvider(
        ProviderStep(kind="tools", tool_calls=calls(("c1", "stub_write_tool", "{}")))
    )

    drive(run, provider, StubWriteTool())

    observation = payloads(run, TOOL_CALL_FINISHED)[0]["observation"]
    assert 'trust="cortex"' in observation
    assert "PROPOSED, NOT YET DONE" in observation
    assert "Do not call this tool again" in observation


def test_two_proposals_in_one_iteration_pause_once_and_list_both(user: User) -> None:
    """ "Reply to her and file a ticket" is one request, and approving half of it
    in ignorance of the other half is not a decision anybody meant to make."""
    run = a_run(user)
    provider = FakeProvider(
        ProviderStep(
            kind="tools",
            tool_calls=calls(
                ("c1", "stub_write_tool", "{}"),
                ("c2", "other_write_tool", "{}"),
            ),
        )
    )

    drive(
        run,
        provider,
        StubWriteTool(),
        StubWriteTool(
            "other_write_tool",
            source="jira",
            action="jira.create_issue",
            payload={"project_key": "ATLAS", "summary": "Follow up"},
            summary="create a Task in ATLAS",
        ),
    )

    types = event_types(run)
    assert types.count(ACTION_PROPOSED) == 2
    assert types.count(RUN_PAUSED) == 1
    assert types.index(RUN_PAUSED) > max(
        index for index, name in enumerate(types) if name == ACTION_PROPOSED
    )
    assert len(payloads(run, RUN_PAUSED)[0]["waiting"]) == 2
    assert AgentAction.objects.filter(agent_run=run).count() == 2


def test_a_read_tool_beside_a_write_tool_still_records_its_observation(user: User) -> None:
    run = a_run(user)
    provider = FakeProvider(
        ProviderStep(
            kind="tools",
            tool_calls=calls(("c1", "stub_tool", '{"q": "x"}'), ("c2", "stub_write_tool", "{}")),
        )
    )

    drive(run, provider, StubTool(), StubWriteTool())

    observations = [p["observation"] for p in payloads(run, TOOL_CALL_FINISHED)]
    assert 'trust="untrusted"' in observations[0]
    assert 'trust="cortex"' in observations[1]


# ---------------------------------------------------------- idempotency --


def test_an_identical_re_proposal_produces_one_row(user: User) -> None:
    """A retried run re-proposing the same write collides instead of queueing a
    duplicate for approval."""
    run = a_run(user)
    provider = FakeProvider(
        ProviderStep(kind="tools", tool_calls=calls(("c1", "stub_write_tool", "{}")))
    )
    drive(run, provider, StubWriteTool())

    # The run is retried: the claim admits `running` and the model proposes the
    # same email again.
    AgentRun.objects.filter(id=run.id).update(status="running")
    provider = FakeProvider(
        ProviderStep(kind="tools", tool_calls=calls(("c2", "stub_write_tool", "{}")))
    )
    drive(run, provider, StubWriteTool())

    assert AgentAction.objects.filter(agent_run=run).count() == 1
    # Only the call that created the row announces it.
    assert len(payloads(run, ACTION_PROPOSED)) == 1


def test_the_stored_key_is_the_hash_of_run_action_and_payload(user: User) -> None:
    run = a_run(user)
    payload = {"to": ["a@y.test"], "subject": "Hi"}
    provider = FakeProvider(
        ProviderStep(kind="tools", tool_calls=calls(("c1", "stub_write_tool", "{}")))
    )
    drive(run, provider, StubWriteTool(payload=payload))

    action = AgentAction.objects.get(agent_run=run)
    assert action.idempotency_key == idempotency_key(run.id, "gmail.send", json.dumps(payload))


@pytest.mark.parametrize(
    ("status", "extra", "expected"),
    [
        ("executed", {"result": {"summary": "the email was sent"}}, "already happened once"),
        ("rejected", {"reject_reason": "we emailed them yesterday"}, "we emailed them yesterday"),
        ("failed", {"error": "gmail refused"}, "gmail refused"),
        ("expired", {}, "expired and can no longer be carried out"),
    ],
)
def test_a_re_proposal_of_a_settled_action_reports_the_decision_and_does_not_pause(
    user: User, status: str, extra: dict[str, Any], expected: str
) -> None:
    run = a_run(user)
    provider = FakeProvider(
        ProviderStep(kind="tools", tool_calls=calls(("c1", "stub_write_tool", "{}")))
    )
    drive(run, provider, StubWriteTool())
    AgentAction.objects.filter(agent_run=run).update(status=status, **extra)

    AgentRun.objects.filter(id=run.id).update(status="running")
    provider = FakeProvider(
        ProviderStep(kind="tools", tool_calls=calls(("c2", "stub_write_tool", "{}"))),
        *answers("The email was already decided."),
    )
    drive(run, provider, StubWriteTool())

    run.refresh_from_db()
    # The run answers rather than pausing again on a decision already made.
    assert run.status == "completed"
    observation = [p["observation"] for p in payloads(run, TOOL_CALL_FINISHED)][-1]
    assert "ALREADY DECIDED" in observation
    assert expected in observation
    assert 'trust="cortex"' in observation


# ------------------------------------------------------------ write limit --


def test_the_hourly_write_limit_refuses_without_recording_anything(
    user: User, settings: Any
) -> None:
    settings.WRITES_PER_USER_PER_HOUR = 1
    run = a_run(user)
    # One write that already went out inside the window.
    _executed_action(user, run, minutes_ago=10)

    provider = FakeProvider(
        ProviderStep(kind="tools", tool_calls=calls(("c1", "stub_write_tool", "{}"))),
        *answers("I could not propose the email."),
    )
    drive(run, provider, StubWriteTool())

    run.refresh_from_db()
    # The run continues to an answer rather than pausing.
    assert run.status == "completed"
    assert AgentAction.objects.filter(agent_run=run, status="pending").count() == 0

    finished = payloads(run, TOOL_CALL_FINISHED)[0]
    assert finished["status"] == "error"
    assert finished["error"] == "write limit reached"
    assert "which is the limit (1)" in finished["observation"]
    assert "Nothing was recorded" in finished["observation"]


def test_a_write_that_went_out_61_minutes_ago_does_not_count(user: User, settings: Any) -> None:
    settings.WRITES_PER_USER_PER_HOUR = 1
    run = a_run(user)
    _executed_action(user, run, minutes_ago=61)

    provider = FakeProvider(
        ProviderStep(kind="tools", tool_calls=calls(("c1", "stub_write_tool", "{}")))
    )
    drive(run, provider, StubWriteTool())

    run.refresh_from_db()
    assert run.status == "awaiting_approval"


def test_an_in_flight_write_counts_against_the_limit(user: User, settings: Any) -> None:
    """`executing` is included deliberately, so a burst of in-flight writes
    cannot slip past."""
    settings.WRITES_PER_USER_PER_HOUR = 1
    run = a_run(user)
    _executed_action(user, run, minutes_ago=1, status="executing")

    provider = FakeProvider(
        ProviderStep(kind="tools", tool_calls=calls(("c1", "stub_write_tool", "{}"))),
        *answers("Could not propose."),
    )
    drive(run, provider, StubWriteTool())

    run.refresh_from_db()
    assert run.status == "completed"


def _executed_action(
    user: User, run: AgentRun, *, minutes_ago: int, status: str = "executed"
) -> AgentAction:
    when = timezone.now() - timedelta(minutes=minutes_ago)
    action = AgentAction.objects.create(
        agent_run=run,
        user=user,
        source="gmail",
        action="gmail.send",
        proposed_payload={"to": ["old@y.test"]},
        status=status,
        idempotency_key=f"earlier-{status}-{minutes_ago}",
        decided_at=when,
        executed_at=when if status == "executed" else None,
    )
    return action


# ------------------------------------------------- the structural guarantee --


def test_the_orchestrator_holds_no_writer(user: User) -> None:
    """Asserted against a full write-enabled registry: `Registry` can only ever
    hold tools, and a tool can only ever return a proposal."""
    registry = Registry(StubTool(), StubWriteTool())
    members = [registry.get(name) for name in registry.names()]

    assert members
    for member in members:
        assert not isinstance(member, Writer)
    assert registry.write_names() == ["stub_write_tool"]


def test_a_read_only_registry_reports_no_write_tool_at_all() -> None:
    assert Registry(StubTool()).write_names() == []
    assert Registry().write_names() == []
