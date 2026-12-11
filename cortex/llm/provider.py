"""The provider-agnostic contract the rest of Cortex uses to talk to a model."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

# The OpenAI chat roles, which every provider in scope speaks.
Role = Literal["system", "user", "assistant", "tool"]


@dataclass(frozen=True)
class ToolCall:
    """The model's request to invoke a tool."""

    id: str
    name: str
    arguments: str


@dataclass(frozen=True)
class Message:
    """One turn of a conversation."""

    role: Role
    content: str
    tool_call_id: str = ""
    tool_calls: tuple[ToolCall, ...] = ()


@dataclass(frozen=True)
class Request:
    """A single generation request."""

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
    """A structured-output contract."""

    name: str
    description: str
    definition: dict[str, Any]


@dataclass(frozen=True)
class Response:
    """The result of a generation."""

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
        """Produce a completion constrained to `schema`."""
        ...

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one embedding vector per input text, in input order."""
        ...
