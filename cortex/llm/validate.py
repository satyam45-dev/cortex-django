"""Proving a pasted API key works, with the cheapest call the provider offers.

Ports `llm.ValidateOpenAIKey`. Listing models costs no tokens, which is what
makes validating at paste time affordable — and validating at paste time is what
turns a wrong key into an inline error rather than a run that fails minutes later
with a provider's stack trace in it.
"""

from __future__ import annotations

import logging

import httpx2
from openai import APIStatusError, OpenAI

from cortex.llm.openai_provider import DEFAULT_BASE_URL

logger = logging.getLogger(__name__)

# Short on purpose: a person is waiting on a form field.
VALIDATE_TIMEOUT = 15.0

# The statuses that are a verdict on the key rather than on the request.
REJECTING_STATUSES = frozenset({401, 403})


class KeyValidationError(Exception):
    """The provider rejected the key, and `reason` is the provider's own words.

    Safe to return verbatim — it describes the user's **own** key — and
    deliberately not logged, because the surrounding text of a 401 body can
    carry the partially-masked key itself.
    """

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def validate_openai_key(
    api_key: str, base_url: str = "", *, http_client: httpx2.Client | None = None
) -> None:
    """Return normally when the key works; raise `KeyValidationError` when the
    provider rejects it, and anything else when the check itself failed."""
    client = OpenAI(
        api_key=api_key,
        base_url=base_url or DEFAULT_BASE_URL,
        timeout=VALIDATE_TIMEOUT,
        max_retries=0,
        http_client=http_client,
    )
    try:
        client.models.list()
    except APIStatusError as exc:
        if exc.status_code in REJECTING_STATUSES:
            raise KeyValidationError(_reason(exc)) from exc
        # Any other status means the check failed and says nothing about the key.
        raise


def _reason(exc: APIStatusError) -> str:
    """The provider's message, or a plain fallback when the body carried none."""
    body = exc.body
    if isinstance(body, dict):
        error = body.get("error")
        if isinstance(error, dict):
            message = error.get("message")
            if isinstance(message, str) and message.strip():
                return message.strip()
        message = body.get("message")
        if isinstance(message, str) and message.strip():
            return message.strip()
    return f"the provider rejected this key (HTTP {exc.status_code})"
