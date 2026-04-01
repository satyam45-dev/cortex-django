"""Nothing a failure writes down may carry a URL, a host or a credential.

Four places a raw error can reach a persisted or served field — `agent_runs.error`,
`run_events` payloads, `tool_calls.error` and `agent_actions.error` — plus the
trace endpoint's rendering of all four. This drives a run whose provider, whose
transport and whose upstream all fail, and greps every string that survived.
"""

from __future__ import annotations

import json
from uuid import uuid4

import httpx
import openai
import pytest
from django.test import Client

from cortex.actions import ActionRegistry
from cortex.models import AgentAction, AgentRun, Conversation, Message, RunEvent, ToolCall, User
from cortex.tasks.writes import use_writers
from cortex.tools.gmail import GmailClient
from cortex.tools.gmail.writers import new_writers as gmail_writers
from cortex.tools.gmail.writetools import WriteConfig
from cortex.tools.jira import JiraClient
from cortex.tools.jira import new_tools as jira_tools
from tests.test_task_write import an_action, run_task
from tests.test_write_tools import StaticTokens

pytestmark = pytest.mark.django_db

# The three things that must never survive a failure.
HOST = "cortex-internal.example.test"
BASE_URL = f"https://{HOST}"
SECRET = "sk-super-secret-key-9f2c"

SECRETS = (BASE_URL, HOST, SECRET)


def a_run(user: User) -> AgentRun:
    conversation = Conversation.objects.create(user=user, title="q")
    Message.objects.create(conversation=conversation, role="user", content="q")
    return AgentRun.objects.create(
        conversation=conversation, query="q", status="pending", model="gpt-4o"
    )


def persisted_strings(run: AgentRun) -> list[str]:
    """Every string this run wrote anywhere a person or a model could read."""
    out: list[str] = []
    row = AgentRun.objects.get(id=run.id)
    out.append(row.error or "")
    out.append(row.answer or "")
    out.extend(json.dumps(event.payload) for event in RunEvent.objects.filter(agent_run=run))
    out.extend(
        (call.error or "") + (call.result_summary or "")
        for call in ToolCall.objects.filter(agent_run=run)
    )
    out.extend(
        (action.error or "") + json.dumps(action.result)
        for action in AgentAction.objects.filter(agent_run=run)
    )
    return out


def assert_clean(strings: list[str]) -> None:
    for text in strings:
        for secret in SECRETS:
            assert secret not in text, f"{secret!r} leaked into {text[:200]!r}"


# ---------------------------------------------------------------- provider --


def leaky_provider_error() -> openai.APIStatusError:
    """The SDK's own exception formats the request URL and the verbatim
    response body — a 401 body carries the partially-masked key."""
    request = httpx.Request("POST", f"{BASE_URL}/v1/chat/completions?api-key={SECRET}")
    response = httpx.Response(401, request=request, json={"error": {"message": SECRET}})
    return openai.APIStatusError(
        f"Error code: 401 - {{'url': '{BASE_URL}', 'key': '{SECRET}'}}",
        response=response,
        body=None,
    )


def test_a_leaky_provider_failure_is_classified_before_it_is_stored(user: User) -> None:
    from cortex.agent.orchestrator import Orchestrator
    from cortex.llm import FakeProvider, ProviderStep
    from cortex.tools import Registry
    from tests.stubtools import StubTool

    run = a_run(user)
    provider = FakeProvider(ProviderStep(kind="tools", error=leaky_provider_error()))

    Orchestrator(provider=provider, registry=Registry(StubTool()), model="gpt-4o").run(run.id)

    row = AgentRun.objects.get(id=run.id)
    assert row.status == "failed"
    # Type and code survive because they are short enumerated identifiers,
    # never free text and never an echo of the request.
    assert row.error.startswith("llm provider returned HTTP 401")
    assert_clean(persisted_strings(run))


# --------------------------------------------------------------- transport --


def test_a_failing_upstream_never_writes_its_url_into_the_transcript(user: User) -> None:
    """The transport strips the URL deliberately: its text reaches tool_calls,
    the event log, the model's transcript and the trace endpoint all at once."""
    from cortex.agent.orchestrator import Orchestrator
    from cortex.llm import FakeProvider, ProviderStep
    from cortex.llm import ToolCall as LLMToolCall
    from cortex.tools import Registry

    run = a_run(user)

    def refuse(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"errorMessages": [f"upstream {request.url} is down"]})

    client = JiraClient(
        base_url=BASE_URL,
        email="a@b.test",
        api_token=SECRET,
        http_client=httpx.Client(transport=httpx.MockTransport(refuse)),
        min_interval=-1.0,
        max_retries=1,
        max_retry_delay=0.01,
    )
    tools = Registry(*jira_tools(client))
    provider = FakeProvider(
        ProviderStep(
            kind="tools",
            tool_calls=(LLMToolCall(id="c1", name="jira_list_projects", arguments="{}"),),
        ),
        ProviderStep(kind="tools", text="I could not reach Jira."),
        ProviderStep(kind="tools", text="I could not reach Jira."),
    )

    Orchestrator(provider=provider, registry=tools, model="gpt-4o").run(run.id)

    calls = list(ToolCall.objects.filter(agent_run=run))
    assert calls and calls[0].status == "error"
    assert_clean(persisted_strings(run))


# ----------------------------------------------------------- write failure --


def test_a_failed_write_records_no_url_or_credential(user: User) -> None:
    run = a_run(user)
    AgentRun.objects.filter(id=run.id).update(status="awaiting_approval")
    action = an_action(user, run)

    def refuse(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": {"message": f"{request.url} exploded"}})

    client = GmailClient(
        token_source=StaticTokens(),
        allow_unscoped=True,
        base_url=BASE_URL,
        http_client=httpx.Client(transport=httpx.MockTransport(refuse)),
        min_interval=-1.0,
        max_retries=1,
        max_retry_delay=0.01,
    )
    registry = ActionRegistry(*gmail_writers(client, WriteConfig(sender="me@x.test")))

    with use_writers(lambda _user_id: registry):
        run_task(action)

    action.refresh_from_db()
    assert action.status == "failed"
    assert action.error
    assert_clean(persisted_strings(run))


# -------------------------------------------------------------- the trace --


def test_the_trace_endpoint_leaks_nothing_either(api_client: Client, user: User) -> None:
    from cortex.agent.orchestrator import Orchestrator
    from cortex.llm import FakeProvider, ProviderStep
    from cortex.tools import Registry
    from tests.stubtools import StubTool

    run = a_run(user)
    Orchestrator(
        provider=FakeProvider(ProviderStep(kind="tools", error=leaky_provider_error())),
        registry=Registry(StubTool()),
        model="gpt-4o",
    ).run(run.id)

    body = api_client.get(f"/api/runs/{run.id}/trace").content.decode()

    for secret in SECRETS:
        assert secret not in body


def test_the_sweep_would_notice_a_leak(user: User) -> None:
    """A guard on the guard: the assertion is only worth anything if it fails on
    a string that does carry a secret."""
    with pytest.raises(AssertionError, match="leaked into"):
        assert_clean([f"boom at {BASE_URL} with {SECRET}"])


def test_an_action_for_a_missing_run_is_not_a_leak_path(user: User) -> None:
    """Belt and braces: a settle that matches no row writes nothing at all."""
    missing = AgentAction(id=uuid4())
    with use_writers(lambda _user_id: ActionRegistry()):
        run_task(missing)
    assert AgentAction.objects.count() == 0
