"""The write half of the tool contract: what performs an approved write.

A read tool answers a question; a write tool changes something somebody else
depends on, and the two cannot share an execution model. A write `Tool.execute`
performs NOTHING — it validates and returns a `Proposal`. Only a `Writer`, held
by the execution task and never by the loop, touches an upstream system.

`Writer` lives in its own module, away from `Tool`, so "the agent loop cannot
cause a side effect" is structural: the orchestrator is handed a `Registry` of
tools and has no import path to anything here.
"""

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
    """Render a value in double quotes for approval copy.

    Python's !r would emit single quotes; the Go backend's %q emits double ones,
    and these summaries cross the wire in a contract both must match.
    """
    return json.dumps(value)


def proposed_observation(summary: str) -> str:
    """The observation a write tool hands back to the model.

    It leaves no room to believe the write happened and no reason to try again:
    a model that reads "sent" tells the user the mail is away, and one that reads
    an ambiguous acknowledgement re-issues the call — which is how one requested
    email becomes three pending approvals.
    """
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
