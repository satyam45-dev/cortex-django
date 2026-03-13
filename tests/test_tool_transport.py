"""The shared transport: throttling, backoff, size limits, and what an error is
allowed to say."""

from __future__ import annotations

import time
from typing import Any

import httpx
import pytest

from cortex.tools.transport import (
    Client,
    StatusError,
    TransportError,
    backoff,
    permanent_status,
    retry_after,
)

BASE = "https://api.service.test"


def client_for(handler: Any, **kwargs: Any) -> Client:
    kwargs.setdefault("min_interval", -1)
    return Client(
        name="svc",
        base_url=BASE,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        **kwargs,
    )


class Sequence:
    """Replays scripted responses and records every request it was sent."""

    def __init__(self, *responses: httpx.Response) -> None:
        self._responses = list(responses)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        index = min(len(self.requests) - 1, len(self._responses) - 1)
        return self._responses[index]


# --------------------------------------------------------- construction --


def test_a_base_url_is_required() -> None:
    with pytest.raises(ValueError, match="base_url is required"):
        Client(name="svc", base_url="  ")


def test_a_non_http_base_url_is_refused() -> None:
    with pytest.raises(ValueError, match="must be http"):
        Client(name="svc", base_url="ftp://files.test")


def test_a_trailing_slash_is_trimmed_so_paths_join_cleanly() -> None:
    sequence = Sequence(httpx.Response(200, json={"ok": True}))
    client = Client(
        name="svc",
        base_url=BASE + "/",
        min_interval=-1,
        http_client=httpx.Client(transport=httpx.MockTransport(sequence)),
    )
    client.get("/v1/thing")
    assert str(sequence.requests[0].url) == f"{BASE}/v1/thing"


# ------------------------------------------------------------- requests --


def test_a_get_decodes_the_json_body_and_sends_accept() -> None:
    sequence = Sequence(httpx.Response(200, json={"total": 3}))
    assert client_for(sequence).get("/v1/search", {"q": "atlas"}) == {"total": 3}
    assert sequence.requests[0].headers["Accept"] == "application/json"
    assert sequence.requests[0].url.params["q"] == "atlas"


def test_configured_headers_ride_on_every_request() -> None:
    sequence = Sequence(httpx.Response(200, json={}))
    client_for(sequence, headers={"Notion-Version": "2026-03-11"}).get("/v1/x")
    assert sequence.requests[0].headers["Notion-Version"] == "2026-03-11"


def test_a_post_body_is_serialised_once_and_replayed_on_the_retry() -> None:
    """An io stream cannot be rewound, so the bytes are built before the loop."""
    sequence = Sequence(httpx.Response(503), httpx.Response(200, json={"ok": True}))
    client = client_for(sequence, max_retry_delay=0.001)
    assert client.post("/v1/thing", {"a": 1}) == {"ok": True}
    assert [r.read() for r in sequence.requests] == [b'{"a": 1}', b'{"a": 1}']


# --------------------------------------------------------------- retries --


def test_a_503_is_retried() -> None:
    sequence = Sequence(httpx.Response(503), httpx.Response(200, json={"ok": True}))
    assert client_for(sequence, max_retry_delay=0.001).get("/v1/x") == {"ok": True}
    assert len(sequence.requests) == 2


def test_a_400_is_not_retried() -> None:
    """A retry cannot fix a request the server has already understood."""
    sequence = Sequence(httpx.Response(400, text="bad jql"))
    with pytest.raises(StatusError) as caught:
        client_for(sequence).get("/v1/x")
    assert len(sequence.requests) == 1
    assert caught.value.permanent() is True


def test_a_429_is_retried_even_though_it_is_below_500() -> None:
    sequence = Sequence(httpx.Response(429), httpx.Response(200, json={}))
    client_for(sequence, max_retry_delay=0.001).get("/v1/x")
    assert len(sequence.requests) == 2


def test_the_retry_budget_is_exhausted_and_the_last_error_escapes() -> None:
    sequence = Sequence(httpx.Response(500, text="boom"))
    with pytest.raises(StatusError, match="HTTP 500"):
        client_for(sequence, max_retries=2, max_retry_delay=0.001).get("/v1/x")
    assert len(sequence.requests) == 3


def test_a_retry_after_header_is_honoured_and_clamped() -> None:
    """The server asked for two seconds; the agent path caps the wait at one."""
    slept: list[float] = []
    sequence = Sequence(
        httpx.Response(429, headers={"Retry-After": "2"}), httpx.Response(200, json={})
    )
    client = client_for(sequence, max_retry_delay=1.0)
    real_sleep = time.sleep
    try:
        time.sleep = slept.append  # type: ignore[assignment]
        client.get("/v1/x")
    finally:
        time.sleep = real_sleep
    assert slept == [1.0]


def test_retry_after_parses_seconds_and_ignores_nonsense() -> None:
    assert retry_after("3") == 3.0
    assert retry_after("  ") == 0.0
    assert retry_after("soon") == 0.0
    assert retry_after("-1") == 0.0


def test_backoff_doubles_and_clamps() -> None:
    assert backoff(1, 0, 8.0) == 0.5
    assert backoff(2, 0, 8.0) == 1.0
    assert backoff(9, 0, 8.0) == 8.0


def test_permanent_status_covers_everything_but_429_and_5xx() -> None:
    assert permanent_status(404) is True
    assert permanent_status(429) is False
    assert permanent_status(503) is False


# -------------------------------------------------------------- throttle --


def test_the_throttle_spaces_two_calls_by_the_minimum_interval() -> None:
    sequence = Sequence(httpx.Response(200, json={}))
    client = client_for(sequence, min_interval=0.05)
    started = time.monotonic()
    client.get("/v1/x")
    client.get("/v1/x")
    assert time.monotonic() - started >= 0.05


def test_a_negative_min_interval_disables_the_throttle() -> None:
    sequence = Sequence(httpx.Response(200, json={}))
    client = client_for(sequence, min_interval=-1)
    started = time.monotonic()
    for _ in range(5):
        client.get("/v1/x")
    assert time.monotonic() - started < 0.05


# ----------------------------------------------------------------- auth --


def test_the_authorizer_runs_once_per_attempt_not_once_per_call() -> None:
    """A token refreshed between a 401 and its retry has to be the one used."""
    tokens: list[str] = []

    def authorize(request: httpx.Request) -> None:
        tokens.append(f"token-{len(tokens) + 1}")
        request.headers["Authorization"] = f"Bearer {tokens[-1]}"

    sequence = Sequence(httpx.Response(503), httpx.Response(200, json={}))
    client = client_for(sequence, authorize=authorize, max_retry_delay=0.001)
    client.get("/v1/x")

    assert len(tokens) == 2
    assert sequence.requests[1].headers["Authorization"] == "Bearer token-2"


# ---------------------------------------------------------------- limits --


def test_an_oversized_success_body_is_refused() -> None:
    sequence = Sequence(httpx.Response(200, content=b"x" * 5000))
    with pytest.raises(TransportError, match="exceeded 1024 bytes"):
        client_for(sequence, max_response_bytes=1024).get("/v1/x")


def test_an_oversized_error_body_is_capped_rather_than_refused() -> None:
    """An HTML error page is not worth buffering, but it must not mask the status."""
    sequence = Sequence(httpx.Response(500, content=b"y" * 5000))
    with pytest.raises(StatusError) as caught:
        client_for(sequence, max_error_body_bytes=64, max_retries=1, max_retry_delay=0.001).get(
            "/v1/x"
        )
    assert len(caught.value.body) == 64


def test_a_body_that_is_not_json_is_reported_as_such_and_not_retried() -> None:
    sequence = Sequence(httpx.Response(200, content=b"<html>hello</html>"))
    with pytest.raises(TransportError) as caught:
        client_for(sequence).get("/v1/x")
    assert caught.value.permanent() is True
    assert len(sequence.requests) == 1


# ---------------------------------------------------------------- errors --


def test_a_transport_error_names_neither_the_host_nor_the_path() -> None:
    """This text lands in tool_calls.error, the event log, the model's
    transcript and the trace endpoint at once."""

    def explode(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    with pytest.raises(TransportError) as caught:
        client_for(explode, max_retries=1, max_retry_delay=0.001).get("/v1/secret-path")

    rendered = str(caught.value)
    assert "api.service.test" not in rendered
    assert "secret-path" not in rendered
    assert rendered == "svc: could not connect"


def test_a_timeout_is_classified_as_one_and_is_retried() -> None:
    attempts: list[int] = []

    def explode(request: httpx.Request) -> httpx.Response:
        attempts.append(1)
        raise httpx.ReadTimeout("timed out", request=request)

    with pytest.raises(TransportError, match="request timed out"):
        client_for(explode, max_retries=1, max_retry_delay=0.001).get("/v1/x")
    assert len(attempts) == 2


def test_a_parse_error_hook_decides_the_error_type() -> None:
    class ServiceError(Exception):
        pass

    sequence = Sequence(httpx.Response(404, json={"message": "gone"}))
    client = client_for(sequence, parse_error=lambda status, body: ServiceError(body.decode()))
    with pytest.raises(ServiceError, match="gone"):
        client.get("/v1/x")


def test_a_status_error_renders_without_a_body_when_there_is_none() -> None:
    assert str(StatusError("jira", 400, "")) == "jira: HTTP 400"
    assert str(StatusError("jira", 400, "bad")) == "jira: HTTP 400: bad"
