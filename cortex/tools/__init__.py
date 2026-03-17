"""The tool contract, the registry, and the argument validator.

`build_demo_registry` is deliberately not re-exported: constructing it imports
every upstream client, and the API process never runs a tool. Callers say
`from cortex.tools.registry import build_demo_registry`.
"""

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
