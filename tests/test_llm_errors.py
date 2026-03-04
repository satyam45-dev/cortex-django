"""`safe_error_message` — the thing that keeps credentials out of the database.

The assertion that matters in every case below is negative: neither the request
URL nor the upstream response body may appear in the output. The SDK's own
exception string formats both, a 401 body carries the partially-masked API key,
and a proxy-style base URL can carry credentials in its query string — and the
destination of this string is `agent_runs.error` and the transcript the trace
panel renders on a screen.
"""

from __future__ import annotations

import asyncio

import httpx2
import openai
import pytest

from cortex.llm import safe_error_message

# A base URL with a credential in the query string, which is the shape a
# proxy/Azure deployment takes and the reason the URL must never be echoed.
SECRET_URL = "https://proxy.internal/v1/chat/completions?api-key=sk-live-SECRET"
SECRET_BODY = "Incorrect API key provided: sk-li***ET99. You can find your API key at ..."


def status_error(status: int, body: dict[str, object] | None) -> openai.APIStatusError:
    request = httpx2.Request("POST", SECRET_URL)
    response = httpx2.Response(status, request=request, text=SECRET_BODY)
    return openai.APIStatusError(
        f"Error code: {status} - {SECRET_BODY} (url {SECRET_URL})",
        response=response,
        body=body,
    )


def test_a_status_error_renders_as_status_type_and_code() -> None:
    exc = status_error(401, {"type": "invalid_request_error", "code": "invalid_api_key"})

    message = safe_error_message(exc)

    assert (
        message
        == "llm provider returned HTTP 401, type=invalid_request_error, code=invalid_api_key"
    )
    assert "proxy.internal" not in message
    assert "sk-live-SECRET" not in message
    assert "sk-li***ET99" not in message
    assert SECRET_BODY not in message


def test_a_status_error_without_type_or_code_still_reports_the_status() -> None:
    assert safe_error_message(status_error(503, None)) == "llm provider returned HTTP 503"


def test_a_timeout_renders_as_a_timeout() -> None:
    exc = openai.APITimeoutError(request=httpx2.Request("POST", SECRET_URL))

    message = safe_error_message(exc)

    assert message == "llm request timed out"
    assert "proxy.internal" not in message


def test_a_cancellation_renders_as_a_cancellation() -> None:
    assert safe_error_message(asyncio.CancelledError()) == "llm request canceled"


@pytest.mark.parametrize(
    "exc",
    [
        openai.APIConnectionError(request=httpx2.Request("POST", SECRET_URL)),
        ValueError(f"dial tcp failed for {SECRET_URL}"),
        RuntimeError(SECRET_BODY),
    ],
)
def test_anything_else_renders_as_a_bare_failure(exc: Exception) -> None:
    """A connection or DNS error embeds the endpoint URL in its own string, so
    only the category is reported."""
    message = safe_error_message(exc)

    assert message == "llm request failed"
    assert "proxy.internal" not in message
    assert SECRET_BODY not in message


def test_no_error_renders_as_an_empty_string() -> None:
    assert safe_error_message(None) == ""
