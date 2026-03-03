"""The hand-rolled, single-origin CORS policy.

The grant is half of this API's CSRF defence — the other half is the required
JSON content type — and it only works because the origin is one exact string.
`Access-Control-Allow-Credentials: true` beside a reflected origin would hand
every website the user's session, which is why nothing here consults a list, a
regex, or the request's own Origin beyond comparing it.
"""

from __future__ import annotations

import pytest
from django.test import Client

from cortex.api.middleware import ALLOW_HEADERS, ALLOW_METHODS, EXEMPT_PATHS, MAX_AGE

pytestmark = pytest.mark.django_db

ALLOWED_ORIGIN = "http://localhost:3000"
OTHER_ORIGIN = "http://evil.example"

GRANT_HEADERS = [
    "Access-Control-Allow-Origin",
    "Access-Control-Allow-Methods",
    "Access-Control-Allow-Credentials",
    "Access-Control-Allow-Headers",
    "Access-Control-Max-Age",
]


@pytest.fixture(autouse=True)
def frontend_origin(settings: pytest.FixtureRequest) -> None:
    settings.FRONTEND_ORIGIN = ALLOWED_ORIGIN  # type: ignore[attr-defined]


def test_the_allowed_origin_receives_every_grant_header(api_client: Client) -> None:
    response = api_client.get("/healthz", headers={"origin": ALLOWED_ORIGIN})

    for header in GRANT_HEADERS:
        assert header in response.headers, header
    assert response.headers["Access-Control-Allow-Origin"] == ALLOWED_ORIGIN
    assert response.headers["Access-Control-Allow-Methods"] == ALLOW_METHODS
    assert response.headers["Access-Control-Allow-Credentials"] == "true"
    assert response.headers["Access-Control-Max-Age"] == MAX_AGE


def test_allow_headers_includes_last_event_id(api_client: Client) -> None:
    """`Last-Event-ID` is not CORS-safelisted, and EventSource sends it when it
    reconnects — only the *first* connect skips the preflight. Without it here,
    a dropped stream mid-run could never resume cross-origin: the reconnect's
    preflight would fail and EventSource gives up for good."""
    response = api_client.get("/healthz", headers={"origin": ALLOWED_ORIGIN})

    assert "Last-Event-ID" in response.headers["Access-Control-Allow-Headers"]
    assert "Last-Event-ID" in ALLOW_HEADERS


def test_the_grant_is_present_on_a_plain_get(api_client: Client) -> None:
    """EventSource does not preflight its first connect, but the browser still
    refuses to deliver the stream unless the response itself carries the
    grant."""
    response = api_client.get("/healthz", headers={"origin": ALLOWED_ORIGIN})

    assert response.headers["Access-Control-Allow-Origin"] == ALLOWED_ORIGIN


def test_another_origin_receives_no_grant_headers(api_client: Client) -> None:
    response = api_client.get("/healthz", headers={"origin": OTHER_ORIGIN})

    for header in GRANT_HEADERS:
        assert header not in response.headers, header


def test_a_preflight_is_204_for_the_allowed_origin(api_client: Client) -> None:
    response = api_client.options("/api/chat", headers={"origin": ALLOWED_ORIGIN})

    assert response.status_code == 204
    assert response.headers["Access-Control-Allow-Origin"] == ALLOWED_ORIGIN


def test_a_preflight_is_204_and_bare_for_any_other_origin(api_client: Client) -> None:
    """A 204 carrying no allow headers is the standard way to refuse a
    preflight: the browser fails the real request and the view never runs."""
    response = api_client.options("/api/chat", headers={"origin": OTHER_ORIGIN})

    assert response.status_code == 204
    for header in GRANT_HEADERS:
        assert header not in response.headers, header


def test_vary_origin_is_always_present(api_client: Client) -> None:
    """Whether the CORS headers appear depends on the request's Origin, so a
    cache must not serve one origin's response to another."""
    for headers in ({}, {"origin": ALLOWED_ORIGIN}, {"origin": OTHER_ORIGIN}):
        response = api_client.get("/healthz", headers=headers)
        assert "Origin" in response.headers["Vary"]


def test_the_admin_index_path_is_exempt_from_the_grant(api_client: Client) -> None:
    """The frontend has no admin UI, so a passing preflight there would only
    authorize whatever happens to be served on port 3000 to queue paid indexing
    crawls."""
    assert "/api/admin/index" in EXEMPT_PATHS

    response = api_client.options("/api/admin/index", headers={"origin": ALLOWED_ORIGIN})

    assert response.status_code == 204
    for header in GRANT_HEADERS:
        assert header not in response.headers, header


def test_an_empty_frontend_origin_does_not_match_an_empty_origin_header(
    api_client: Client, settings: pytest.FixtureRequest
) -> None:
    """The empty-string comparison trap: without the explicit non-empty check,
    a request with no Origin header would match "" == "" and pick up
    empty-valued allow headers, which is a grant to nothing that still looks
    like a grant."""
    settings.FRONTEND_ORIGIN = ""  # type: ignore[attr-defined]

    response = api_client.get("/healthz", headers={"origin": ""})

    for header in GRANT_HEADERS:
        assert header not in response.headers, header
