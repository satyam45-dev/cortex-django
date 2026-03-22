"""POST /api/admin/index.

The content-type check is the interesting one: it is CSRF defence rather than
validation, it has to run on a bodyless POST — which is the shape `make index`
and every CSRF payload send — and the CORS grant deliberately does not cover
this path at all, so no browser can reach it from the allowed origin either.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from django.test import Client
from django.test.utils import override_settings

from cortex.models import User
from cortex.tasks import use_enqueuer
from tests.conftest import RecordingEnqueuer, sign_in

pytestmark = pytest.mark.django_db

JSON = "application/json"
PATH = "/api/admin/index"
FRONTEND = "http://localhost:3000"


@pytest.fixture(autouse=True)
def indexed_sources(settings: Any) -> None:
    settings.DEMO_JIRA = True
    settings.DEMO_NOTION = True
    settings.DEMO_GMAIL = True


@pytest.fixture
def admin_client(db: None) -> Client:
    with override_settings(ADMIN_EMAILS=["boss@example.test"]):
        yield sign_in(Client(), User.objects.create(email="boss@example.test"))


def post(client: Client, body: object = None, content_type: str = JSON, **extra: str) -> Any:
    """A None body is a genuinely bodyless POST — the shape `make index` and
    every CSRF payload send. Django's client drops CONTENT_TYPE when there is no
    body, so it is set on the environ directly."""
    if body is None:
        return client.post(
            PATH, data="", content_type=content_type, CONTENT_TYPE=content_type, **extra
        )
    return client.post(PATH, data=json.dumps(body), content_type=content_type, **extra)


# ------------------------------------------------------------------ gate ----


def test_an_admin_session_may_queue_a_reindex(admin_client: Client) -> None:
    enqueuer = RecordingEnqueuer()
    with use_enqueuer(enqueuer):
        response = post(admin_client, {})

    assert response.status_code == 202
    assert response.json() == {"queued": ["gmail", "jira", "notion"]}
    assert enqueuer.index_sources == ["gmail", "jira", "notion"]


def test_an_ordinary_session_is_forbidden(api_client: Client, user: User) -> None:
    response = post(api_client, {})

    assert response.status_code == 403
    assert response.json() == {"error": "admin access required"}


def test_the_operator_token_qualifies(anonymous_client: Client, settings: Any) -> None:
    """It is the credential `make index` and the scripts carry."""
    settings.AUTH_API_TOKEN = "operator-token"
    with use_enqueuer(RecordingEnqueuer()):
        response = post(anonymous_client, {}, HTTP_AUTHORIZATION="Bearer operator-token")

    assert response.status_code == 202


def test_an_unauthenticated_caller_is_unauthorized(anonymous_client: Client) -> None:
    assert post(anonymous_client, {}).status_code == 401


# --------------------------------------------------------- content type ----


def test_a_bodyless_post_with_no_content_type_is_refused(admin_client: Client) -> None:
    """The bug the Go build had: the check sat behind an "empty body returns
    early" branch, so it never ran on the path every caller actually uses."""
    enqueuer = RecordingEnqueuer()
    with use_enqueuer(enqueuer):
        response = admin_client.post(PATH, data="", content_type="text/plain")

    assert response.status_code == 415
    assert enqueuer.index_sources == []


def test_a_bodyless_post_with_a_content_type_is_accepted(admin_client: Client) -> None:
    with use_enqueuer(RecordingEnqueuer()):
        assert post(admin_client).status_code == 202


# ----------------------------------------------------------------- body ----


def test_one_named_source_queues_only_that_source(admin_client: Client) -> None:
    enqueuer = RecordingEnqueuer()
    with use_enqueuer(enqueuer):
        response = post(admin_client, {"source": "notion"})

    assert response.json() == {"queued": ["notion"]}
    assert enqueuer.index_sources == ["notion"]


def test_an_unknown_source_names_the_valid_ones(admin_client: Client) -> None:
    enqueuer = RecordingEnqueuer()
    with use_enqueuer(enqueuer):
        response = post(admin_client, {"source": "slack"})

    assert response.status_code == 400
    assert response.json() == {"error": "unknown source slack; expected one of gmail, jira, notion"}
    assert enqueuer.index_sources == []


def test_an_unknown_field_is_refused(admin_client: Client) -> None:
    response = post(admin_client, {"sources": ["jira"]})

    assert response.status_code == 400
    assert response.json() == {"error": "invalid JSON body"}


def test_no_indexing_configured_is_unavailable(admin_client: Client, settings: Any) -> None:
    settings.DEMO_JIRA = settings.DEMO_NOTION = settings.DEMO_GMAIL = False

    response = post(admin_client, {})

    assert response.status_code == 503


def test_a_broker_failure_is_reported_as_a_failure_not_a_partial_success(
    admin_client: Client,
) -> None:
    """A 202 listing two of three sources reads as "done" to a script."""

    class Broken(RecordingEnqueuer):
        def enqueue_index_source(self, source: str) -> None:
            raise RuntimeError("broker unreachable")

    with use_enqueuer(Broken()):
        response = post(admin_client, {})

    assert response.status_code == 500
    assert response.json() == {"error": "failed to queue indexing"}


# ----------------------------------------------------------------- cors ----


def test_the_allowed_origin_cannot_preflight_this_path(anonymous_client: Client) -> None:
    """There is no admin UI, so a passing preflight would only authorize
    whatever happens to be served on port 3000 to queue paid crawls."""
    response = anonymous_client.options(
        PATH, HTTP_ORIGIN=FRONTEND, HTTP_ACCESS_CONTROL_REQUEST_METHOD="POST"
    )

    assert response.status_code == 204
    assert "Access-Control-Allow-Origin" not in response.headers
