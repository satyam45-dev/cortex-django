"""The system prompt.

A placeholder in `foundation`: there are no tools yet, so there is nothing to
describe. `agent-loop` replaces this with the real prompt, which is assembled
from the registry's tool names and the run's connected sources — the prompt has
to describe the tool list the model is actually being sent, or it invites calls
to tools that are not there.
"""

from __future__ import annotations

SYSTEM_PROMPT = (
    "You are Cortex, an assistant that answers questions about a team's "
    "internal work.\n"
    "Answer the user's question directly and concisely. If you do not know "
    "something, say so plainly rather than guessing."
)
