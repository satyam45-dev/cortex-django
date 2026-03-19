"""GET / PUT / DELETE /api/settings/llm-key — bring-your-own-key.

Ports `internal/api/settings.go`. The key itself is returned by no endpoint and
logged by no handler; everything the API will ever say about a stored key is its
provider and last four characters.
"""

from __future__ import annotations

import logging

from django.conf import settings
from django.http import HttpRequest, HttpResponse
from ninja import Schema

from cortex.api.auth import current_user
from cortex.api.body import decode_json, text_field
from cortex.api.errors import ApiError, NotFound
from cortex.api.router import api
from cortex.keys.service import NoKeyError, build_key_service
from cortex.llm import KeyValidationError, validate_openai_key

logger = logging.getLogger(__name__)

NO_KEY = "no llm key on file"

# The schema admits gemini so adding it later is an implementation rather than a
# migration — hence a 422 that names it rather than "provider must be openai".
PROVIDERS = ("openai", "gemini")


class LLMKeyInfo(Schema):
    """Mirrors `LLMKeyInfo` in the frozen contract."""

    provider: str
    last4: str


@api.get("/settings/llm-key", response={200: LLMKeyInfo}, url_name="get_llm_key")
def get_llm_key(request: HttpRequest) -> LLMKeyInfo:
    user = current_user(request)
    try:
        provider, last4 = build_key_service().info(user.id)
    except NoKeyError as exc:
        raise NotFound(NO_KEY) from exc
    return LLMKeyInfo(provider=provider, last4=last4)


@api.put("/settings/llm-key", response={200: LLMKeyInfo}, url_name="put_llm_key")
def put_llm_key(request: HttpRequest) -> LLMKeyInfo:
    """Validate the key against its provider with one live call, then store it
    encrypted."""
    user = current_user(request)
    payload = decode_json(request)

    provider = text_field(payload, "provider")
    if provider == "gemini":
        raise ApiError(422, "gemini support is coming soon")
    if provider != "openai":
        raise ApiError(422, f"provider must be one of: {', '.join(PROVIDERS)}")
    api_key = text_field(payload, "key")
    if not api_key:
        raise ApiError(422, "key is required")

    try:
        validate_openai_key(api_key, str(settings.OPENAI_BASE_URL))
    except KeyValidationError as exc:
        # The provider's own words about the user's own key — safe to return,
        # and deliberately not logged: the surrounding body can carry the key.
        raise ApiError(422, exc.reason) from exc
    except Exception as exc:
        # The check itself failed, which says nothing about the key. Logged
        # without the key, because nothing here ever carries it.
        logger.error("settings: key validation call failed", extra={"error": type(exc).__name__})
        raise ApiError(502, "could not reach the provider to validate the key — try again") from exc

    last4 = build_key_service().save(user.id, provider, api_key)
    return LLMKeyInfo(provider=provider, last4=last4)


@api.delete("/settings/llm-key", url_name="delete_llm_key")
def delete_llm_key(request: HttpRequest) -> HttpResponse:
    user = current_user(request)
    try:
        build_key_service().delete(user.id)
    except NoKeyError as exc:
        raise NotFound(NO_KEY) from exc
    return HttpResponse(status=204)
