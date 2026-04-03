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

    A leak fix, not politeness: the OpenAI SDK's exception string carries the
    request URL and the verbatim response body — a 401 body holds the masked key,
    and a proxied base URL can hold credentials — and both would land in
    `agent_runs.error` and the trace panel. So the original is logged and only
    `type` and `code` survive, being short enumerated identifiers.
    """
    if exc is None:
        return ""

    logger.warning("llm call failed", exc_info=exc)

    # Ordered first for readability; a timeout is a connection error, not a
    # status error, so the branches cannot both match.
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
