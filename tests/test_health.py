"""GET /healthz.

The database is checked, not just the process. A server that accepts connections
but cannot reach Postgres answers every real request with a 500, and a health
check that reports "ok" through that is worse than none — it keeps a broken
instance in the load balancer.
"""

from __future__ import annotations

from typing import Any
from unittest import mock

import pytest
from django.test import Client

pytestmark = pytest.mark.django_db


def test_healthz_is_ok_when_the_database_answers(api_client: Client) -> None:
    response = api_client.get("/healthz")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_healthz_is_degraded_when_the_database_ping_raises(api_client: Client) -> None:
    def exploding_cursor(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("connection refused")

    with mock.patch("cortex.api.health.connection.cursor", side_effect=exploding_cursor):
        response = api_client.get("/healthz")

    assert response.status_code == 503
    assert response.json() == {"status": "degraded"}


def test_healthz_is_not_mounted_under_the_api_prefix(api_client: Client) -> None:
    """It is the platform's liveness probe, and a health check that depends on
    this API's auth and CORS stack is checking the wrong thing."""
    assert api_client.get("/api/healthz").status_code == 404
