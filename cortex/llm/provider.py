"""The provider-agnostic contract the rest of Cortex uses to talk to a model.

Ports `internal/llm/provider.go`. Nothing outside this package imports an SDK
type, so swapping providers — or standing a fake in during a test — is a matter
of supplying another object that satisfies `Provider`.

The dataclasses are frozen and hold tuples rather than lists. A `Request` is
handed to a provider, recorded verbatim by `FakeProvider`, and in the agent loop
replayed on the next iteration; a mutable message list shared between those three
readers is a bug waiting for somebody to append to it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

# The OpenAI chat roles, which every provider in scope speaks.
Role = Literal["system", "user", "assistant", "tool"]


@dataclass(frozen=True)
class ToolCall:
    """The model's request to invoke a tool.

    `arguments` is the raw JSON the model produced and is **not** guaranteed to
    match the tool's schema — or even to be valid JSON. Callers validate before
    executing; the provider layer's job is to hand over what was said, not to
    judge it.
    """

    id: str
    name: str
    arguments: str


@dataclass(frozen=True)
class Message:
    """One turn of a conversation.

    For a `tool` message, `tool_call_id` identifies the assistant tool call this
    message answers. For an `assistant` message that requested tools,
    `tool_calls` carries those requests so the exchange can be replayed back to
    the model on the next iteration of the agent loop — a model that cannot see
    its own prior requests beside their results has no way to reason about them.
    """

    role: Role
    content: str
    tool_call_id: str = ""
    tool_calls: tuple[ToolCall, ...] = ()


@dataclass(frozen=True)
class Request:
    """A single generation request.

    `model` and `max_tokens` fall back to the provider's configured defaults
    when empty/zero.
    """

    model: str
    system: str
    messages: Sequence[Message]
    max_tokens: int = 0


@dataclass(frozen=True)
class ToolDef:
    """A tool the model may call. `parameters` is a JSON Schema object."""

    name: str
    description: str
    parameters: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Schema:
    """A structured-output contract.

    `definition` is sent in strict mode, which the OpenAI API accepts only for a
    restricted subset of JSON Schema: every property must appear in `required`,
    and every object must set `"additionalProperties": false`. A schema that
    violates either is rejected at request time rather than producing a loosely
    conforming answer — which is the behaviour we want, because a citation
    payload missing a field is worse than no citation pass at all.
    """

    name: str
    description: str
    definition: dict[str, Any]


@dataclass(frozen=True)
class Response:
    """The result of a generation.

    `text` and `tool_calls` are mutually exclusive in practice: the model either
    answers or asks for tools.
    """

    text: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    input_tokens: int = 0
    output_tokens: int = 0


@runtime_checkable
class Provider(Protocol):
    """The interface every LLM backend implements."""

    def generate(self, req: Request) -> Response:
        """Produce a text completion."""
        ...

    def generate_with_tools(self, req: Request, tools: Sequence[ToolDef]) -> Response:
        """Produce either a text completion or a set of tool calls."""
        ...

    def generate_structured(self, req: Request, schema: Schema) -> Response:
        """Produce a completion constrained to `schema`.

        `Response.text` is the JSON document. It parses against the schema only
        insofar as the provider enforces strict mode, so callers still decode
        defensively.
        """
        ...

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one embedding vector per input text, in input order."""
        ...
