"""GET /api/runs/{id}/trace — everything one run did."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from django.db.models import F, Func, IntegerField, Value
from django.db.models.functions import Cast, NullIf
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

    # Four queries, not one join: the cardinalities differ, and joining would
    # multiply the transcript by the evidence count.
    events = RunEvent.objects.filter(agent_run_id=parsed).order_by("seq")
    tool_calls = ToolCall.objects.filter(agent_run_id=parsed).order_by("seq")
    evidence = Evidence.objects.filter(agent_run_id=parsed).order_by("seq")
    citations = (
        Citation.objects.filter(agent_run_id=parsed)
        .select_related("evidence")
        # Numeric marker order ([2] before [10]), as Go sorts: a run's citations
        # share one created_at, so time cannot order them.
        .annotate(
            marker_number=Cast(
                NullIf(
                    Func(
                        F("marker"), Value(r"\D"), Value(""), Value("g"), function="regexp_replace"
                    ),
                    Value(""),
                ),
                IntegerField(),
            )
        )
        .order_by(F("marker_number").asc(nulls_last=True), "marker")
    )

    return assemble_trace(run, list(events), list(tool_calls), list(evidence), list(citations))
