"""The tool contract, the registry, and the argument validator."""

from cortex.tools.base import (
    MAX_SNIPPET_CHARS,
    Document,
    DocumentSource,
    EvidenceItem,
    InvalidArgumentError,
    Proposal,
    Proposing,
    Registry,
    Tool,
    ToolError,
    ToolResult,
    snippet,
)
from cortex.tools.schema import canonical_json, validate

__all__ = [
    "MAX_SNIPPET_CHARS",
    "Document",
    "DocumentSource",
    "EvidenceItem",
    "InvalidArgumentError",
    "Proposal",
    "Proposing",
    "Registry",
    "Tool",
    "ToolError",
    "ToolResult",
    "canonical_json",
    "snippet",
    "validate",
]
