"""Scriptable tools: `FakeProvider` scripts what the model says, these script
what the world says back. Not named `test_*` because pytest collects by name."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Any

from cortex.tools import EvidenceItem, Proposal, ToolResult
from cortex.tools.write import proposed_observation


class StubTool:
    """A tool whose result — or failure — the test decides.

    Every call is recorded, which is how the dedupe and retry tests assert how
    many times the upstream was actually reached.
    """

    def __init__(
        self,
        name: str = "stub_tool",
        *,
        description: str = "A stub tool.",
        schema: dict[str, Any] | None = None,
        behaviour: Callable[[str], ToolResult] | None = None,
    ) -> None:
        self._name = name
        self._description = description
        self._schema: dict[str, Any] = (
            schema
            if schema is not None
            else {
                "type": "object",
                "properties": {"q": {"type": "string", "description": "What to look for."}},
                "required": ["q"],
            }
        )
        self._behaviour = behaviour or (lambda args: ToolResult(content=f"stub result for {args}"))
        self._lock = threading.Lock()
        self.calls: list[str] = []

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return self._description

    @property
    def schema(self) -> dict[str, Any]:
        return self._schema

    def execute(self, args: str) -> ToolResult:
        with self._lock:
            self.calls.append(args)
        return self._behaviour(args)


def evidence(external_id: str = "ATLAS-1", *, source: str = "jira") -> EvidenceItem:
    return EvidenceItem(
        source=source,
        external_id=external_id,
        title=f"{external_id} summary",
        url=f"https://example.test/browse/{external_id}",
        snippet="the specific text the claim rests on",
    )


class PermanentError(Exception):
    """An upstream failure a retry cannot help with, e.g. a 400."""

    def permanent(self) -> bool:
        return True


class TransientError(Exception):
    """An upstream failure worth one more attempt, e.g. a 503."""

    def permanent(self) -> bool:
        return False


class SlowTool(StubTool):
    """A tool that outlasts the per-attempt timeout every time, so the retry is
    seen to get a fresh budget rather than the leftovers of an expired one."""

    def __init__(self, delay: float, name: str = "slow_tool") -> None:
        super().__init__(name)
        self._delay = delay
        self.started: list[float] = []

    def execute(self, args: str) -> ToolResult:
        with self._lock:
            self.calls.append(args)
            self.started.append(time.monotonic())
        time.sleep(self._delay)
        return ToolResult(content="eventually")


class StubWriteTool(StubTool):
    """A write tool: it validates nothing and performs nothing, it proposes.

    The marker method is what the registry and the system prompt read before any
    tool has been called, so it is what a test asserts the gate against.
    """

    def __init__(
        self,
        name: str = "stub_write_tool",
        *,
        source: str = "gmail",
        action: str = "gmail.send",
        payload: dict[str, Any] | None = None,
        summary: str = "send an email from me@x.test to a@y.test",
    ) -> None:
        super().__init__(name, schema={"type": "object", "properties": {}})
        self._source = source
        self._action = action
        self._payload = payload if payload is not None else {"to": ["a@y.test"], "subject": "Hi"}
        self._summary = summary

    def proposes_write(self) -> None:
        """The marker. It exists to be implemented, not called."""

    def execute(self, args: str) -> ToolResult:
        with self._lock:
            self.calls.append(args)
        return ToolResult(
            content=proposed_observation(self._summary),
            proposal=Proposal(
                source=self._source,
                action=self._action,
                payload=self._payload,
                summary=self._summary,
            ),
        )
