"""A scripted `Provider`.

Ports the scripted fake in the Go build's `internal/agent/testsupport_test.go`,
and it is the single most important test asset in this project. Every agent-loop
behaviour worth asserting — an answer, a tool call, the iteration cap, a bad
argument, a failing tool, an oversized result — is a property of *what the model
returns*, so the model is the thing that has to be scriptable.

It lives in `cortex/llm/` rather than under `tests/` because it is not only a
test fixture: the eval harness and the management commands use it to exercise a
run without spending money.

Two properties are the point, and both are about failing loudly:

* **Running out of steps raises.** A loop that makes a call the script did not
  predict is exactly the drift these tests exist to catch. A fake that returned
  an empty response instead would let the loop spin, or hang, and the test would
  report a timeout somewhere unrelated.
* **`kind` asserts which entry point was reached.** `generate_with_tools` is a
  reasoning turn, `generate` is the utility summary or the forced final answer,
  `generate_structured` is the citation pass. A loop that reaches the right
  number of calls through the wrong doors is still broken.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Literal

from cortex.llm.provider import (
    Message,
    Provider,
    Request,
    Response,
    Schema,
    ToolCall,
    ToolDef,
)

# Which provider entry point a step expects. "any" asserts nothing.
StepKind = Literal["any", "tools", "plain", "structured"]

# The entry point a recorded call actually reached. "embed" is included so an
# unexpected embedding call is reported as what it was rather than as a missing
# step of some other kind.
CallKind = Literal["plain", "tools", "structured", "embed"]

# Human-readable names, so a mismatch message names the method a reader can grep
# for rather than an internal tag.
_METHOD_NAMES: dict[str, str] = {
    "any": "any",
    "plain": "generate",
    "tools": "generate_with_tools",
    "structured": "generate_structured",
    "embed": "embed",
}


class FakeProviderError(AssertionError):
    """A scripted expectation was not met.

    An `AssertionError` on purpose: an unscripted call or a wrong entry point is
    a failed assertion about the code under test, and inheriting from
    `AssertionError` makes pytest render it as one.
    """


@dataclass(frozen=True)
class RecordedCall:
    """One observed provider invocation, captured verbatim."""

    kind: CallKind
    model: str = ""
    system: str = ""
    messages: tuple[Message, ...] = ()
    tools: tuple[ToolDef, ...] = ()
    schema: Schema | None = None
    texts: tuple[str, ...] = ()

    @property
    def method(self) -> str:
        return _METHOD_NAMES[self.kind]


@dataclass
class ProviderStep:
    """One queued response.

    `assert_call` runs extra checks on the request that triggered this step,
    from inside the fake — which is how a test asserts the *shape* of a call
    (that the summary turn carries the tool output, say) without the fake
    needing to know what any particular test cares about.

    `error` makes this step raise instead of answering, which is how the failure
    paths are driven without a network.
    """

    kind: StepKind = "any"
    text: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    input_tokens: int = 0
    output_tokens: int = 0
    error: Exception | None = None
    assert_call: Callable[[RecordedCall], None] | None = None
    # Vectors handed back by `embed`, in input order.
    embeddings: list[list[float]] = field(default_factory=list)


class FakeProvider:
    """Replays a FIFO queue of scripted steps and records every call."""

    def __init__(self, *steps: ProviderStep) -> None:
        self._steps: list[ProviderStep] = list(steps)
        self._next = 0
        self._lock = threading.Lock()
        self.calls: list[RecordedCall] = []

    # ------------------------------------------------------------- Provider --

    def generate(self, req: Request) -> Response:
        return self._respond(
            RecordedCall(
                kind="plain",
                model=req.model,
                system=req.system,
                messages=tuple(req.messages),
            )
        )

    def generate_with_tools(self, req: Request, tools: Sequence[ToolDef]) -> Response:
        return self._respond(
            RecordedCall(
                kind="tools",
                model=req.model,
                system=req.system,
                messages=tuple(req.messages),
                tools=tuple(tools),
            )
        )

    def generate_structured(self, req: Request, schema: Schema) -> Response:
        return self._respond(
            RecordedCall(
                kind="structured",
                model=req.model,
                system=req.system,
                messages=tuple(req.messages),
                schema=schema,
            )
        )

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        step = self._claim(RecordedCall(kind="embed", texts=tuple(texts)))
        if step.error is not None:
            raise step.error
        return [list(vector) for vector in step.embeddings]

    # ------------------------------------------------------------ internals --

    @property
    def remaining(self) -> int:
        """Steps not yet consumed.

        A test that scripted three steps and asserts this is zero has checked
        that the loop made every call it was supposed to — the other half of the
        assertion that it made no call it was not.
        """
        with self._lock:
            return len(self._steps) - self._next

    def _respond(self, call: RecordedCall) -> Response:
        step = self._claim(call)
        if step.error is not None:
            raise step.error
        return Response(
            text=step.text,
            tool_calls=step.tool_calls,
            input_tokens=step.input_tokens,
            output_tokens=step.output_tokens,
        )

    def _claim(self, call: RecordedCall) -> ProviderStep:
        """Record `call`, take the next step, and check it against the call."""
        with self._lock:
            index = self._next
            self._next += 1
            self.calls.append(call)
            step = self._steps[index] if index < len(self._steps) else None

        if step is None:
            raise FakeProviderError(
                f"FakeProvider: unscripted call #{index + 1} to {call.method} "
                f"({len(call.messages)} messages); the script has "
                f"{len(self._steps)} step(s)"
            )
        if step.kind != "any" and step.kind != call.kind:
            raise FakeProviderError(
                f"FakeProvider: call #{index + 1} reached {call.method}, "
                f"expected {_METHOD_NAMES[step.kind]}"
            )
        if step.assert_call is not None:
            step.assert_call(call)
        return step


def _implements_provider(provider: FakeProvider) -> Provider:
    """Checked by mypy, for the reason the real provider carries the same line:
    a fake that has drifted from the interface is a test asset that proves
    nothing about the code it stands in for."""
    return provider
