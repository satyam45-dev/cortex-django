"""The scripted provider.

Two properties carry the weight, and both are about failing loudly. A fake that
returned an empty response when its script ran out would let a loop spin or hang,
and the test would report a timeout somewhere unrelated to the bug. A fake that
did not check *which* entry point was reached would pass a loop that made the
right number of calls through the wrong doors.
"""

from __future__ import annotations

import pytest

from cortex.llm import (
    FakeProvider,
    FakeProviderError,
    Message,
    ProviderStep,
    RecordedCall,
    Request,
    Schema,
    ToolCall,
)

REQUEST = Request(model="gpt-4o", system="you are cortex", messages=[])


def request_with(*messages: Message) -> Request:
    return Request(model="gpt-4o", system="you are cortex", messages=list(messages))


def test_steps_are_returned_in_order() -> None:
    provider = FakeProvider(
        ProviderStep(text="first", input_tokens=1, output_tokens=2),
        ProviderStep(text="second"),
    )

    first = provider.generate(REQUEST)
    second = provider.generate(REQUEST)

    assert first.text == "first"
    assert first.input_tokens == 1
    assert first.output_tokens == 2
    assert second.text == "second"
    assert provider.remaining == 0


def test_a_step_can_carry_tool_calls() -> None:
    call = ToolCall(id="c1", name="jira_search", arguments="{}")
    provider = FakeProvider(ProviderStep(kind="tools", tool_calls=(call,)))

    response = provider.generate_with_tools(REQUEST, [])

    assert response.tool_calls == (call,)


def test_a_kind_mismatch_names_both_entry_points() -> None:
    provider = FakeProvider(ProviderStep(kind="tools", text="x"))

    with pytest.raises(FakeProviderError) as raised:
        provider.generate(REQUEST)

    message = str(raised.value)
    assert "generate_with_tools" in message
    assert "generate" in message


def test_kind_any_accepts_every_entry_point() -> None:
    provider = FakeProvider(ProviderStep(text="a"), ProviderStep(text="b"), ProviderStep(text="c"))

    provider.generate(REQUEST)
    provider.generate_with_tools(REQUEST, [])
    provider.generate_structured(REQUEST, Schema(name="s", description="d", definition={}))

    assert [call.kind for call in provider.calls] == ["plain", "tools", "structured"]


def test_running_out_of_steps_raises() -> None:
    provider = FakeProvider(ProviderStep(text="only one"))
    provider.generate(REQUEST)

    with pytest.raises(FakeProviderError, match="unscripted call #2"):
        provider.generate(REQUEST)


def test_calls_record_the_system_prompt_and_the_full_message_list() -> None:
    provider = FakeProvider(ProviderStep(text="ok"))
    messages = (Message(role="user", content="one"), Message(role="assistant", content="two"))

    provider.generate(request_with(*messages))

    assert len(provider.calls) == 1
    call = provider.calls[0]
    assert call.model == "gpt-4o"
    assert call.system == "you are cortex"
    assert call.messages == messages
    assert call.method == "generate"


def test_a_step_can_assert_the_shape_of_the_call_that_triggered_it() -> None:
    seen: list[int] = []

    def assert_call(call: RecordedCall) -> None:
        seen.append(len(call.messages))

    provider = FakeProvider(ProviderStep(text="ok", assert_call=assert_call))
    provider.generate(request_with(Message(role="user", content="q")))

    assert seen == [1]


def test_a_step_can_raise_instead_of_answering() -> None:
    provider = FakeProvider(ProviderStep(error=RuntimeError("provider is down")))

    with pytest.raises(RuntimeError, match="provider is down"):
        provider.generate(REQUEST)


def test_an_unscripted_embed_is_reported_as_an_embed() -> None:
    provider = FakeProvider()

    with pytest.raises(FakeProviderError, match="embed"):
        provider.embed(["a"])
    assert provider.calls[0].texts == ("a",)


def test_embeddings_can_be_scripted() -> None:
    provider = FakeProvider(ProviderStep(embeddings=[[0.1, 0.2], [0.3, 0.4]]))

    assert provider.embed(["a", "b"]) == [[0.1, 0.2], [0.3, 0.4]]
