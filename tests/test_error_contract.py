"""Every non-2xx body is exactly `{"error": "..."}`.

Not a style choice. The frontend's API client reads `body.error` on every
failure and routes on two of those strings; a handler that returns a different
shape does not produce a worse message, it produces a client that navigates
nowhere. The assertions below compare the *key set*, so an extra key fails even
when `error` is present and correct.
"""

from __future__ import annotations

import json
import uuid
from typing import Any

import pytest
from django.test import Client, RequestFactory
from ninja.errors import ValidationError

from cortex.api.router import handle_validation_error
from cortex.models import User

pytestmark = pytest.mark.django_db


def test_a_not_found_route_answers_in_the_error_shape(api_client: Client) -> None:
    response = api_client.get("/api/does-not-exist")

    assert response.status_code == 404
    body = response.json()
    assert set(body.keys()) == {"error"}
    assert isinstance(body["error"], str)


def test_a_handled_not_found_answers_in_the_error_shape(user: User, api_client: Client) -> None:
    response = api_client.get(f"/api/runs/{uuid.uuid4()}")

    assert response.status_code == 404
    assert response.json() == {"error": "run not found"}


def test_an_unhandled_exception_answers_in_the_error_shape(
    user: User, api_client: Client, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The message is generic and the detail is logged, never returned: an
    unhandled exception's string routinely carries a query, a URL or a
    credential."""

    def explode(request: Any) -> User:
        raise RuntimeError("secret detail: postgres://user:password@host/db")

    monkeypatch.setattr("cortex.api.runs.current_user", explode)

    response = api_client.get(f"/api/runs/{uuid.uuid4()}")

    assert response.status_code == 500
    body = response.json()
    assert set(body.keys()) == {"error"}
    assert "password" not in body["error"]


def test_a_request_validation_failure_is_reshaped_from_ninjas_default() -> None:
    """Ninja's own shape is `{"detail": [...]}`, which no frontend code path
    reads — it reaches the user as "request failed (422)". This asserts the
    override, by calling the registered handler with the error Ninja would
    raise."""
    error = ValidationError(
        [{"type": "missing", "loc": ("body", "payload", "message"), "msg": "Field required"}]
    )
    response = handle_validation_error(RequestFactory().post("/api/chat"), error)

    assert response.status_code == 422
    body = json.loads(response.content)
    assert set(body.keys()) == {"error"}
    assert body["error"] == "message: Field required"
