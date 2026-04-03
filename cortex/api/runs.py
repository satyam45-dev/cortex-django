"""GET /api/runs/{id} — the polling half of the async chat flow.

Ports `internal/api/runs.go`.
"""

from __future__ import annotations

from uuid import UUID

from django.http import HttpRequest
from ninja import Schema

from cortex.api.auth import current_user
from cortex.api.errors import BadRequest, NotFound
from cortex.api.router import api
from cortex.models import AgentRun


class RunResponse(Schema):
    """Mirrors `RunResponse` in the frozen contract.

    `answer` and `error` are sent as null, never omitted: a poller has to tell a
    working run from one that finished with nothing to say. Hence no
    `exclude_none` on the operation below.
    """

    run_id: UUID
    conversation_id: UUID
    status: str
    answer: str | None
    error: str | None
    model: str | None
    latency_ms: int | None
    input_tokens: int | None
    output_tokens: int | None


@api.get("/runs/{run_id}", response={200: RunResponse}, url_name="get_run")
def get_run(request: HttpRequest, run_id: str) -> RunResponse:
    try:
        parsed = UUID(run_id)
    except (AttributeError, TypeError, ValueError) as exc:
        raise BadRequest("run id must be a UUID") from exc

    user = current_user(request)

    # Ownership in the query, not in Python: the run id is caller-supplied, and
    # the join through conversations is what stops this being an IDOR.
    run = AgentRun.objects.filter(id=parsed, conversation__user_id=user.id).first()
    if run is None:
        # The same answer for "does not exist" and "is not yours", so the
        # endpoint does not confirm which ids exist.
        raise NotFound("run not found")

    return RunResponse(
        run_id=run.id,
        conversation_id=run.conversation_id,
        status=run.status,
        answer=run.answer,
        error=run.error,
        model=run.model,
        latency_ms=run.latency_ms,
        input_tokens=run.input_tokens,
        output_tokens=run.output_tokens,
    )
