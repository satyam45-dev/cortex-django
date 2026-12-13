"""Limiting a run to the sources a person chose for one question."""

from __future__ import annotations

from collections.abc import Sequence

from cortex.agent.prompt import Sources
from cortex.tools.base import Registry

NO_CHOSEN_SOURCES_REASON = (
    "none of the sources chosen for this question is available — pick another, or connect "
    "it on the Connections page"
)

# The knowledge base spans every source, so it cannot honour a subset.
KNOWLEDGE_BASE_TOOL = "search_knowledge_base"
SOURCES = ("jira", "notion", "gmail")


def tool_source(name: str) -> str:
    """The source a tool belongs to by name prefix, or "" (the knowledge base)."""
    return next((s for s in SOURCES if name.startswith(s + "_")), "")


def restrict_sources(
    registry: Registry, sources: Sources, chosen: Sequence[str] | None
) -> tuple[Registry, Sources, bool]:
    """The run's tools limited to `chosen`, and whether anything usable is left."""
    if not chosen:
        return registry, sources, True
    available = sorted({tool_source(n) for n in registry.names()} - {""})
    kept = [s for s in available if s in chosen]
    if len(kept) == len(available):
        return registry, sources, True
    filtered = registry.filter(
        lambda name: name != KNOWLEDGE_BASE_TOOL and tool_source(name) in ("", *kept)
    )
    return filtered, Sources(mode=sources.mode, connected=tuple(kept), chosen=True), bool(kept)
