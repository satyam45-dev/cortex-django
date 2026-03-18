"""GET /api/runs/{id}/trace — everything one run did.

Ports `internal/api/trace.go`. The observability endpoint and the backend half of
the live trace panel: it answers "why did the agent say that?" with the
transcript, the tool arguments and latencies, the evidence, and the mapping from
each [n] marker in the answer to the source behind it.
"""

from __future__ import annotations

from typing import Any
from uuid import UUID

from django.http import HttpRequest

from cortex.agent.trace import assemble_trace
from cortex.api.auth import current_user
from cortex.api.errors import BadRequest, NotFound
from cortex.api.router import api
from cortex.models import AgentRun, Citation, Evidence, RunEvent, ToolCall


@api.get("/runs/{run_id}/trace", url_name="get_run_trace")
def get_run_trace(request: HttpRequest, run_id: str) -> dict[str, Any]:
    try:
        parsed = UUID(run_id)
    except (AttributeError, TypeError, ValueError) as exc:
        raise BadRequest("run id must be a UUID") from exc

    user = current_user(request)

    # Ownership is part of the lookup, exactly as in GET /api/runs/{id}: the run
    # id is caller-supplied, and a trace exposes far more than the answer does.
    run = AgentRun.objects.filter(id=parsed, conversation__user_id=user.id).first()
    if run is None:
        raise NotFound("run not found")

    # Four separate queries rather than one join: they return different
    # cardinalities, and a single query would multiply the transcript by the
    # evidence count. The ownership check above has already gated all of them.
    events = RunEvent.objects.filter(agent_run_id=parsed).order_by("seq")
    tool_calls = ToolCall.objects.filter(agent_run_id=parsed).order_by("seq")
    evidence = Evidence.objects.filter(agent_run_id=parsed).order_by("seq")
    citations = (
        Citation.objects.filter(agent_run_id=parsed)
        .select_related("evidence")
        .order_by("created_at", "id")
    )

    return assemble_trace(run, list(events), list(tool_calls), list(evidence), list(citations))
