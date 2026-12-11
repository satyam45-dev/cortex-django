"""The write half of the tool contract: what performs an approved write."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True)
class WriteOutcome:
    """What performing one approved action produced."""

    # Prose, because it is read back to the model on resume and relayed to a
    # person, e.g. "created ATLAS-101".
    summary: str
    # The message id / issue key / page id that proves the write landed.
    detail: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class Writer(Protocol):
    """Performs one approved action against its upstream system."""

    def action(self) -> str:
        """The proposal action name this writer performs, e.g. "gmail.send"."""
        ...

    def execute(self, payload: str) -> WriteOutcome:
        """Perform the write from the HUMAN-APPROVED final payload, which may
        differ from what the agent proposed."""
        ...


def quoted(value: str) -> str:
    """Render a value in double quotes for approval copy."""
    return json.dumps(value)


def proposed_observation(summary: str) -> str:
    """The observation a write tool hands back to the model."""
    return (
        f"PROPOSED, NOT YET DONE: {summary}\n"
        "Nothing has been sent, created, or changed. The request has been recorded and is now "
        "waiting for a person to approve, edit, or reject it.\n"
        "This run will pause here and continue automatically once that decision is made, and you "
        "will be told what was decided. Do not call this tool again for the same request — the "
        "proposal already exists, and calling again would ask a person to approve the same thing "
        "twice.\n"
        "If you have other things to propose or look up for this question, do them now; otherwise "
        "stop and wait."
    )
