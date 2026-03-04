"""The OpenAI provider, against a mocked transport.

**Why a transport and not respx.** The task list asked for respx, and respx
patches `httpx`. The OpenAI SDK in this project's lock file has moved to
`httpx2`, which respx does not patch at all — a respx route would match nothing
and the call would go to the real API with a fake key. So the client is handed
an `httpx2.MockTransport` instead: the same technique (assert the outgoing
request, script the response), applied to the transport the SDK actually uses.
Nothing here reaches the network.
"""

from __future__ import annotations

import json
from typing import Any

import httpx2
import pytest

from cortex.llm import (
    Message,
    OpenAIProvider,
    ProviderError,
    Request,
    Schema,
    ToolCall,
    ToolDef,
)


def provider_for(handler: Any) -> OpenAIProvider:
    return OpenAIProvider(
        api_key="test-key",
        base_url="http://llm.test/v1",
        default_model="gpt-4o",
        embedding_model="text-embedding-3-small",
        http_client=httpx2.Client(transport=httpx2.MockTransport(handler)),
    )


def chat_response(
    *, content: str | None = "", tool_calls: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 0,
        "model": "gpt-4o",
        "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
        "usage": {"prompt_tokens": 21, "completion_tokens": 9, "total_tokens": 30},
    }


class Recorder:
    """Captures the request the SDK actually put on the wire."""

    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload
        self.url = ""
        self.body: dict[str, Any] = {}

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.url = str(request.url)
        self.body = json.loads(request.content)
        return httpx2.Response(200, json=self.payload)


def test_generate_sends_the_system_prompt_first_and_no_tools() -> None:
    recorder = Recorder(chat_response(content="the answer"))
    provider = provider_for(recorder)

    response = provider.generate(
        Request(
            model="gpt-4o",
            system="you are cortex",
            messages=[
                Message(role="user", content="first"),
                Message(role="assistant", content="second"),
                Message(role="user", content="third"),
            ],
        )
    )

    assert recorder.url == "http://llm.test/v1/chat/completions"
    assert recorder.body["model"] == "gpt-4o"
    # Position is not decoration for a chat model: it is what makes the system
    # prompt the system prompt.
    assert recorder.body["messages"][0] == {"role": "system", "content": "you are cortex"}
    assert [m["content"] for m in recorder.body["messages"][1:]] == ["first", "second", "third"]
    # A plain generation must not advertise tools; a model handed tools will use
    # them, and the utility and final-answer turns are deliberately toolless.
    assert "tools" not in recorder.body

    assert response.text == "the answer"
    assert response.input_tokens == 21
    assert response.output_tokens == 9
    assert response.tool_calls == ()


def test_generate_with_tools_maps_calls_including_unparseable_arguments() -> None:
    """`arguments` is raw text the model produced and is not guaranteed to be
    JSON at all. The provider hands over what was said; validating it is the
    registry's job, and swallowing a malformed call here would hide the most
    interesting failure the loop has to handle."""
    recorder = Recorder(
        chat_response(
            content=None,
            tool_calls=[
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "jira_search", "arguments": '{"jql": "project = X"}'},
                },
                {
                    "id": "call_2",
                    "type": "function",
                    "function": {"name": "notion_search", "arguments": "{not json"},
                },
            ],
        )
    )
    provider = provider_for(recorder)

    response = provider.generate_with_tools(
        Request(model="gpt-4o", system="s", messages=[Message(role="user", content="q")]),
        [ToolDef(name="jira_search", description="search", parameters={"type": "object"})],
    )

    assert recorder.body["tools"][0]["function"]["name"] == "jira_search"
    assert recorder.body["tools"][0]["function"]["parameters"] == {"type": "object"}
    assert response.text == ""
    assert response.tool_calls == (
        ToolCall(id="call_1", name="jira_search", arguments='{"jql": "project = X"}'),
        ToolCall(id="call_2", name="notion_search", arguments="{not json"),
    )


def test_assistant_turns_replay_their_own_tool_calls() -> None:
    """The model has to see its own prior requests beside the tool results, or
    the results are answers to questions it has no record of asking."""
    recorder = Recorder(chat_response(content="done"))
    provider = provider_for(recorder)

    provider.generate(
        Request(
            model="gpt-4o",
            system="s",
            messages=[
                Message(role="user", content="q"),
                Message(
                    role="assistant",
                    content="",
                    tool_calls=(ToolCall(id="call_1", name="t", arguments="{}"),),
                ),
                Message(role="tool", content="observation", tool_call_id="call_1"),
            ],
        )
    )

    assistant = recorder.body["messages"][2]
    assert assistant["tool_calls"][0]["id"] == "call_1"
    assert assistant["tool_calls"][0]["function"]["name"] == "t"
    tool = recorder.body["messages"][3]
    assert tool == {"role": "tool", "content": "observation", "tool_call_id": "call_1"}


def test_generate_structured_requests_strict_mode() -> None:
    recorder = Recorder(chat_response(content='{"citations": []}'))
    provider = provider_for(recorder)

    definition = {
        "type": "object",
        "properties": {"citations": {"type": "array", "items": {"type": "string"}}},
        "required": ["citations"],
        "additionalProperties": False,
    }
    provider.generate_structured(
        Request(model="gpt-4o", system="s", messages=[Message(role="user", content="q")]),
        Schema(name="citation_pass", description="cite the answer", definition=definition),
    )

    response_format = recorder.body["response_format"]
    assert response_format["type"] == "json_schema"
    assert response_format["json_schema"]["name"] == "citation_pass"
    # Strict mode is what makes the provider enforce the shape server-side, so a
    # model that returns prose around its JSON fails at request time instead of
    # turning a recoverable step into a parse error.
    assert response_format["json_schema"]["strict"] is True
    assert response_format["json_schema"]["schema"] == definition


def test_embed_returns_vectors_in_input_order() -> None:
    """The API may return embeddings out of order; `index` says where each
    belongs. Trusting arrival order would pair chunks with the wrong vectors,
    which reads later as "retrieval is bad" rather than as a bug."""

    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200,
            json={
                "object": "list",
                "model": "text-embedding-3-small",
                "data": [
                    {"object": "embedding", "index": 2, "embedding": [0.5, 0.6]},
                    {"object": "embedding", "index": 0, "embedding": [0.1, 0.2]},
                    {"object": "embedding", "index": 1, "embedding": [0.3, 0.4]},
                ],
                "usage": {"prompt_tokens": 3, "total_tokens": 3},
            },
        )

    provider = provider_for(handler)

    assert provider.embed(["a", "b", "c"]) == [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]


def test_embed_with_no_input_does_not_call_the_api() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        raise AssertionError("embed([]) must not reach the network")

    assert provider_for(handler).embed([]) == []


def test_a_completion_with_no_choices_is_an_error() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200,
            json={
                "id": "x",
                "object": "chat.completion",
                "created": 0,
                "model": "gpt-4o",
                "choices": [],
                "usage": {"prompt_tokens": 1, "completion_tokens": 0, "total_tokens": 1},
            },
        )

    with pytest.raises(ProviderError):
        provider_for(handler).generate(
            Request(model="gpt-4o", system="s", messages=[Message(role="user", content="q")])
        )
