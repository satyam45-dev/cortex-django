"""The tool contract and the registry the agent loop resolves calls through.

`content` is what the model sees and is re-charged on every later iteration, so
tools compact aggressively; `evidence` is what citations join against, so a
result without it makes claims that can never be sourced. The registry does not
validate arguments — the loop does, so a bad call becomes a correctable
observation rather than a dead run.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Protocol, runtime_checkable

from cortex.llm import ToolDef


class ToolError(Exception):
    """Base class for a failure raised by a tool's own code."""


class InvalidArgumentError(ToolError):
    """The arguments were wrong, not the upstream system.

    The loop checks for it to skip the retry: a malformed issue key will be
    malformed the second time too.
    """


# Evidence rows are persisted per run and rendered in the trace, so a 4KB
# description in every snippet would bloat both.
MAX_SNIPPET_CHARS = 300


def snippet(text: str) -> str:
    """Collapse whitespace and cap at `MAX_SNIPPET_CHARS`."""
    collapsed = " ".join(text.split())
    if len(collapsed) <= MAX_SNIPPET_CHARS:
        return collapsed
    return collapsed[:MAX_SNIPPET_CHARS].strip() + "…"


@dataclass(frozen=True)
class EvidenceItem:
    """A single citable source behind a tool result."""

    source: str
    # Unique per ITEM, not per document: evidence dedupes on (source,
    # external_id), so a comment and its issue need different ids.
    external_id: str
    title: str = ""
    url: str = ""
    snippet: str = ""
    # None when unknown — an absent timestamp is honest, a zero one is not.
    timestamp: datetime | None = None


@dataclass(frozen=True)
class Document:
    """One indexable unit of source content.

    Declared beside `ToolResult` rather than in `cortex.rag` to keep the arrows
    pointing one way: a source's crawl lives in that source's package because it
    reuses the same client helpers the tools do, and the shared type living in
    the RAG layer would make every tool package import it.
    """

    # Matches `EvidenceItem.source`, so an indexed citation and a live one are
    # the same shape.
    source: str
    # The upsert key with `source`, so it must be stable across crawls — an id,
    # not a title.
    external_id: str
    title: str = ""
    url: str = ""
    # Already flattened out of whatever markup the source uses.
    content: str = ""
    # Source-specific fields worth keeping (a status, a sender). Stored as
    # jsonb; not embedded.
    metadata: dict[str, Any] = field(default_factory=dict)
    # None when unknown — an absent timestamp is honest, a zero one is not.
    timestamp: datetime | None = None


@runtime_checkable
class DocumentSource(Protocol):
    """A system that can be crawled for indexable content.

    `fetch_all` returns everything in one list rather than streaming: the corpora
    here are thousands of documents at most, the crawl is bounded by a per-source
    cap, and the indexer needs the whole set anyway to batch its embedding calls.
    """

    def name(self) -> str: ...

    def fetch_all(self) -> list[Document]: ...


@dataclass(frozen=True)
class Proposal:
    """A write a tool wants performed, returned instead of performing it.

    `payload` is the complete final request: a human approves this exact JSON,
    so anything left undecided would be something nobody approved.
    """

    source: str
    action: str
    payload: dict[str, Any] = field(default_factory=dict)
    summary: str = ""


@dataclass(frozen=True)
class ToolResult:
    """What a tool returns. `proposal` is set only by a write tool."""

    content: str
    evidence: tuple[EvidenceItem, ...] = ()
    proposal: Proposal | None = None


@runtime_checkable
class Tool(Protocol):
    """One capability the agent can invoke."""

    @property
    def name(self) -> str:
        """The identifier the model calls, e.g. "jira_search_issues"."""
        ...

    @property
    def description(self) -> str:
        """Prompt text, charged on every call in the loop. Keep it tight."""
        ...

    @property
    def schema(self) -> dict[str, Any]:
        """A JSON Schema object describing the arguments."""
        ...

    def execute(self, args: str) -> ToolResult:
        """Run against the raw JSON the model produced. Raising is safe."""
        ...


@runtime_checkable
class Proposing(Protocol):
    """Marks a tool that proposes a write instead of performing one.

    A marker rather than an inferred property: the prompt must say whether the
    run can propose writes before any tool has been called.
    """

    def proposes_write(self) -> None: ...


class Registry:
    """Resolves tool names and renders the definitions sent to the model."""

    def __init__(self, *tools: Tool) -> None:
        """Fails on an empty or duplicate name, or a schema that is not a JSON
        object — wiring mistakes far cheaper to hit at startup than mid-run."""
        self._by_name: dict[str, Tool] = {}
        for tool in tools:
            name = tool.name
            if not name:
                raise ValueError("tools: a tool has an empty name")
            if name in self._by_name:
                raise ValueError(f"tools: duplicate tool name {name!r}")
            schema = tool.schema
            if not isinstance(schema, dict):
                raise ValueError(f"tools: tool {name!r} has an invalid schema: not a JSON object")
            try:
                json.dumps(schema)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"tools: tool {name!r} has an invalid schema: {exc}") from exc
            self._by_name[name] = tool

        # Sorted so definitions() is deterministic, which keeps prompts — and
        # provider-side prompt caching — reproducible.
        self._names = sorted(self._by_name)

    def get(self, name: str) -> Tool | None:
        return self._by_name.get(name)

    def names(self) -> list[str]:
        return list(self._names)

    def write_names(self) -> list[str]:
        """Tools that propose writes. Empty means this run cannot write at all."""
        return [name for name in self._names if isinstance(self._by_name[name], Proposing)]

    def definitions(self) -> list[ToolDef]:
        return [
            ToolDef(
                name=self._by_name[name].name,
                description=self._by_name[name].description,
                parameters=self._by_name[name].schema,
            )
            for name in self._names
        ]

    def __len__(self) -> int:
        return len(self._by_name)
