"""The shared HTTP core behind Jira, Notion and Gmail.

The three differ in almost everything a REST client cares about and are
identical in the parts that are hard: retrying with backoff that honours a
server's `Retry-After`, serializing one process's own requests against a
per-account budget, capping how much of a response is buffered, and never
letting a URL or a credential escape into an error string. Two hooks carry the
variation — `authorize` and `parse_error`.

Named `transport` rather than `httpx` because that is the client it is built on.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from collections.abc import Callable, Mapping
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.parse import urlparse

import httpx

logger = logging.getLogger(__name__)

# Bounds one round trip. The agent loop imposes its own shorter per-tool
# deadline; this is the backstop for callers without one, notably the seeder.
DEFAULT_TIMEOUT = 30.0
DEFAULT_MAX_RETRIES = 4
# Keeps bulk work under a provider's budget instead of discovering the limit by
# being throttled.
DEFAULT_MIN_INTERVAL = 0.120
# Short for the agent path, where a call sits inside a per-tool budget. Bulk
# callers raise it: a throttled bulk write is answered with Retry-After 30-60s.
DEFAULT_MAX_RETRY_DELAY = 8.0
DEFAULT_MAX_RESPONSE_BYTES = 4 << 20
DEFAULT_MAX_ERROR_BODY_BYTES = 8 << 10
RETRY_BASE_DELAY = 0.5


def permanent_status(status: int) -> bool:
    """Whether a status makes retrying pointless.

    Every integration's error type exposes this as `permanent()` so the agent
    loop can decide whether a failed tool call deserves a second attempt.
    """
    return status < 500 and status != 429


# Matches any absolute URL, however it is spelled.
_URL_IN_TEXT = re.compile(r"\bhttps?://\S+", re.IGNORECASE)

URL_REDACTED = "[url removed]"


def redact_urls(text: str) -> str:
    """Strip absolute URLs out of text an upstream system supplied.

    Our own errors never carry a URL, but a provider's message can echo the
    request back — proxies and gateways do it routinely — and that text becomes
    a tool observation, a stored event, a `tool_calls.error` row and a line in
    the trace panel all at once. A request URL carries the host and, with a
    query string, can carry the credential.
    """
    return _URL_IN_TEXT.sub(URL_REDACTED, text)


class TransportError(Exception):
    """A transport-level failure, carrying only the service and the category.

    The URL is stripped deliberately: this text reaches `tool_calls.error`, the
    event log, the model's transcript and the trace endpoint, all at once.
    """

    def __init__(self, service: str, message: str, *, is_permanent: bool = False) -> None:
        super().__init__(f"{service}: {message}")
        self.service = service
        self.message = message
        self._permanent = is_permanent

    def permanent(self) -> bool:
        return self._permanent


class StatusError(Exception):
    """The fallback error when a client supplies no `parse_error`."""

    def __init__(self, service: str, status_code: int, body: str) -> None:
        self.service = service
        self.status_code = status_code
        self.body = body
        rendered = f"{service}: HTTP {status_code}"
        if body:
            rendered += f": {redact_urls(body)}"
        super().__init__(rendered)

    def permanent(self) -> bool:
        return permanent_status(self.status_code)


def retry_after(value: str) -> float:
    """Parse a `Retry-After`, sent either as seconds or as an HTTP date."""
    trimmed = value.strip()
    if not trimmed:
        return 0.0
    try:
        seconds = int(trimmed)
    except ValueError:
        pass
    else:
        return float(seconds) if seconds >= 0 else 0.0
    try:
        when = parsedate_to_datetime(trimmed)
    except (TypeError, ValueError):
        return 0.0
    delay = float(when.timestamp()) - time.time()
    return delay if delay > 0 else 0.0


def backoff(attempt: int, server_delay: float, max_delay: float) -> float:
    """A server-supplied delay wins over exponential growth, both clamped."""
    if server_delay > 0:
        return min(server_delay, max_delay)
    return min(RETRY_BASE_DELAY * 2.0 ** (attempt - 1), max_delay)


def _category(exc: Exception) -> str:
    """Classify a transport failure without naming what was dialled."""
    if isinstance(exc, httpx.TimeoutException):
        return "request timed out"
    if isinstance(exc, httpx.ConnectError):
        return "could not connect"
    if isinstance(exc, httpx.ProtocolError):
        return "protocol error"
    return "request failed"


class Client:
    """One service's HTTP transport.

    Safe for concurrent use, and it serializes its own requests through a
    throttle: the agent may run several tool calls at once and a provider counts
    them against a single per-account budget.
    """

    def __init__(
        self,
        *,
        name: str,
        base_url: str,
        http_client: httpx.Client | None = None,
        max_retries: int = 0,
        # 0 means the default; negative disables throttling, which tests use.
        min_interval: float = 0.0,
        max_retry_delay: float = 0.0,
        max_response_bytes: int = 0,
        max_error_body_bytes: int = 0,
        headers: Mapping[str, str] | None = None,
        authorize: Callable[[httpx.Request], None] | None = None,
        parse_error: Callable[[int, bytes], Exception] | None = None,
    ) -> None:
        self.name = name or "transport"
        base = base_url.strip().rstrip("/")
        if not base:
            raise ValueError(f"{self.name}: base_url is required")
        parsed = urlparse(base)
        if parsed.scheme not in {"http", "https"}:
            raise ValueError(f"{self.name}: base_url must be http(s), got {parsed.scheme!r}")
        self.base_url = base

        self._http = http_client or httpx.Client(timeout=DEFAULT_TIMEOUT)
        self._max_retries = max_retries if max_retries > 0 else DEFAULT_MAX_RETRIES
        if min_interval == 0.0:
            self._min_interval = DEFAULT_MIN_INTERVAL
        else:
            self._min_interval = max(min_interval, 0.0)
        self._max_retry_delay = max_retry_delay if max_retry_delay > 0 else DEFAULT_MAX_RETRY_DELAY
        self._max_response_bytes = (
            max_response_bytes if max_response_bytes > 0 else DEFAULT_MAX_RESPONSE_BYTES
        )
        self._max_error_body_bytes = (
            max_error_body_bytes if max_error_body_bytes > 0 else DEFAULT_MAX_ERROR_BODY_BYTES
        )
        # Copied so a caller mutating its mapping afterwards cannot change what
        # this client sends.
        self._headers = dict(headers or {})
        self._authorize = authorize
        self._parse_error = parse_error

        # Guards _next and is held ACROSS the sleep, so concurrent callers queue
        # rather than all waking at once and firing together.
        self._lock = threading.Lock()
        self._next = 0.0

    def get(self, path: str, params: Mapping[str, Any] | None = None) -> Any:
        return self.request("GET", path, params=params)

    def post(self, path: str, body: Any = None, *, decode: bool = True) -> Any:
        return self.request("POST", path, body=body, decode=decode)

    def put(self, path: str, body: Any = None, *, decode: bool = True) -> Any:
        return self.request("PUT", path, body=body, decode=decode)

    def request(
        self,
        method: str,
        path: str,
        *,
        params: Mapping[str, Any] | None = None,
        body: Any = None,
        raw_body: bytes | None = None,
        content_type: str = "",
        headers: Mapping[str, str] | None = None,
        decode: bool = True,
    ) -> Any:
        """Issue a request, retrying throttled and server-side failures.

        The body is serialised once up front so a retry replays the same bytes.
        """
        payload = raw_body
        if payload is None and body is not None:
            payload = json.dumps(body).encode()
            content_type = content_type or "application/json"

        url = self.base_url + path
        last_error: Exception | None = None
        server_delay = 0.0

        for attempt in range(self._max_retries + 1):
            if attempt > 0:
                delay = backoff(attempt, server_delay, self._max_retry_delay)
                logger.warning(
                    "retrying request",
                    extra={"service": self.name, "attempt": attempt, "delay": delay},
                )
                time.sleep(delay)
            self._throttle()

            try:
                return self._attempt(method, url, params, payload, content_type, headers, decode)
            except _Retryable as retryable:
                last_error = retryable.cause
                server_delay = retryable.retry_after

        raise last_error if last_error else TransportError(self.name, "request failed")

    def _attempt(
        self,
        method: str,
        url: str,
        params: Mapping[str, Any] | None,
        payload: bytes | None,
        content_type: str,
        extra_headers: Mapping[str, str] | None,
        decode: bool,
    ) -> Any:
        sent: dict[str, str] = {"Accept": "application/json"}
        sent.update(self._headers)
        if extra_headers:
            sent.update(extra_headers)
        if payload is not None and content_type:
            sent["Content-Type"] = content_type

        request = self._http.build_request(
            method, url, params=dict(params) if params else None, content=payload, headers=sent
        )
        if self._authorize is not None:
            # Once per ATTEMPT, so a token refreshed between a 401 and its retry
            # is the one actually used.
            self._authorize(request)

        try:
            response = self._http.send(request, stream=True)
        except httpx.RequestError as exc:
            raise _Retryable(TransportError(self.name, _category(exc)), 0.0) from exc

        try:
            if 200 <= response.status_code < 300:
                if not decode:
                    self._read(response, self._max_error_body_bytes, strict=False)
                    return None
                raw = self._read(response, self._max_response_bytes, strict=True)
                if not raw.strip():
                    return None
                try:
                    return json.loads(raw)
                except ValueError as exc:
                    raise TransportError(
                        self.name, "response was not valid JSON", is_permanent=True
                    ) from exc

            raw = self._read(response, self._max_error_body_bytes, strict=False)
            error = self._build_error(response.status_code, raw)
            if permanent_status(response.status_code):
                raise error
            raise _Retryable(error, retry_after(response.headers.get("Retry-After", "")))
        finally:
            response.close()

    def _read(self, response: httpx.Response, limit: int, *, strict: bool) -> bytes:
        """Read at most `limit` bytes. `strict` refuses an oversized body."""
        chunks: list[bytes] = []
        total = 0
        for chunk in response.iter_bytes():
            total += len(chunk)
            if total > limit:
                if strict:
                    raise TransportError(
                        self.name,
                        f"response exceeded {limit} bytes",
                        is_permanent=True,
                    )
                keep = limit - (total - len(chunk))
                if keep > 0:
                    chunks.append(chunk[:keep])
                break
            chunks.append(chunk)
        return b"".join(chunks)

    def _build_error(self, status: int, body: bytes) -> Exception:
        if self._parse_error is not None:
            return self._parse_error(status, body)
        return StatusError(self.name, status, body.decode("utf-8", "replace").strip())

    def _throttle(self) -> None:
        if self._min_interval <= 0:
            return
        with self._lock:
            wait = self._next - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self._next = time.monotonic() + self._min_interval


class _Retryable(Exception):
    """Internal: carries a failure worth another attempt back to the retry loop."""

    def __init__(self, cause: Exception, retry_after_seconds: float) -> None:
        super().__init__(str(cause))
        self.cause = cause
        self.retry_after = retry_after_seconds
