"""Classifying a provider failure into something safe to persist.

Ports `llm.SafeErrorMessage` from `internal/llm/openai.go`.
"""

from __future__ import annotations

import asyncio
import logging

import httpx
import openai

logger = logging.getLogger(__name__)


def safe_error_message(exc: BaseException | None) -> str:
    """Render `exc` as a short, classified reason that is safe to store and show.

    This is not politeness, it is a leak fix. The OpenAI SDK's exception string
    formats the full request URL and the verbatim upstream response body: a 401
    body contains the partially-masked API key, and a proxy- or Azure-style
    `OPENAI_BASE_URL` can carry credentials in its query string. Both would
    otherwise land in `agent_runs.error` and in the `run_events` transcript —
    which the trace panel exists to render, i.e. straight onto a screen.

    So the original is logged and only the category is returned. `type` and
    `code` survive because they are short enumerated identifiers
    (`invalid_request_error`, `rate_limit_exceeded`), never free text and never
    an echo of the request.
    """
    if exc is None:
        return ""

    logger.warning("llm call failed", exc_info=exc)

    # Checked before the status branch: APITimeoutError is a connection error,
    # not a status error, so the two cannot both match — but ordering it first
    # keeps the intent readable.
    if isinstance(exc, openai.APITimeoutError | httpx.TimeoutException | TimeoutError):
        return "llm request timed out"

    # Python's equivalent of Go's context.Canceled. A cancelled call has no
    # upstream answer to classify and must not read as a provider fault.
    if isinstance(exc, asyncio.CancelledError):
        return "llm request canceled"

    if isinstance(exc, openai.APIStatusError):
        message = f"llm provider returned HTTP {exc.status_code}"
        error_type = getattr(exc, "type", None)
        if error_type:
            message += f", type={error_type}"
        code = getattr(exc, "code", None)
        if code:
            message += f", code={code}"
        return message

    # Anything else (DNS, TLS, a connection reset) can embed the endpoint URL,
    # so only the category is reported.
    return "llm request failed"
