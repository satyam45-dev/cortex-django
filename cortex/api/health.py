"""Liveness, including database reachability."""

from __future__ import annotations

import logging

from django.db import connection
from django.http import HttpRequest, JsonResponse

logger = logging.getLogger(__name__)


def healthz(request: HttpRequest) -> JsonResponse:
    """GET /healthz -> 200 {"status":"ok"} | 503 {"status":"degraded"}"""
    try:
        with connection.cursor() as cursor:
            cursor.execute("SELECT 1")
            cursor.fetchone()
    except Exception:
        logger.exception("healthz: database ping failed")
        return JsonResponse({"status": "degraded"}, status=503)
    return JsonResponse({"status": "ok"})
