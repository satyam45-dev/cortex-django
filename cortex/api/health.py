"""Liveness, including database reachability."""

from __future__ import annotations

import logging

from django.db import connection
from django.http import HttpRequest, JsonResponse

logger = logging.getLogger(__name__)


def healthz(request: HttpRequest) -> JsonResponse:
    """GET /healthz -> 200 {"status":"ok"} | 503 {"status":"degraded"}

    The database is checked, not just the process: a server that accepts
    connections but cannot reach Postgres answers every real request with a 500,
    and a health check that says "ok" through that is worse than none — it keeps
    a broken instance in the load balancer.
    """
    try:
        with connection.cursor() as cursor:
            cursor.execute("SELECT 1")
            cursor.fetchone()
    except Exception:
        logger.exception("healthz: database ping failed")
        return JsonResponse({"status": "degraded"}, status=503)
    return JsonResponse({"status": "ok"})
