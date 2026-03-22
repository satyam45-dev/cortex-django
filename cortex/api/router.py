"""The Ninja API instance and its error handling.

**On CSRF.** This API is called cross-origin with a session cookie and carries no
CSRF token, relying instead on a single exact CORS origin plus a required JSON
content type that forces a preflight. Ninja 1.x has no
`csrf` constructor argument — CSRF enforcement there is a property of the
`django_auth` class, which this project does not use — and
`CsrfViewMiddleware` is deliberately absent from `MIDDLEWARE`. So there is
nothing to switch off here; the absence is the configuration, which is exactly
why it is written down rather than left to be inferred.

`openapi_url=None` alongside `docs_url=None`: turning off the docs page while
leaving the schema served is a half-measure that still publishes the full
surface of an authenticated API to anonymous callers.
"""

from __future__ import annotations

import logging
from typing import Any

from django.http import Http404, HttpRequest, HttpResponse
from ninja import NinjaAPI
from ninja.errors import AuthenticationError, ValidationError

from cortex.api.auth import CortexAuth
from cortex.api.errors import ApiError

logger = logging.getLogger(__name__)

api = NinjaAPI(
    urls_namespace="api",
    docs_url=None,
    openapi_url=None,
    title="Cortex",
    auth=CortexAuth(),
)


@api.exception_handler(ApiError)
def handle_api_error(request: HttpRequest, exc: ApiError) -> HttpResponse:
    response = api.create_response(request, {"error": exc.message, **exc.extra}, status=exc.status)
    for name, value in exc.headers.items():
        response.headers[name] = value
    return response


@api.exception_handler(AuthenticationError)
def handle_unauthenticated(request: HttpRequest, exc: AuthenticationError) -> HttpResponse:
    """Ninja's default body is `{"detail": ...}`, which no client path reads.

    One message for every cause — no session, an unknown one, a wrong bearer —
    because telling a caller which of those it was is free help.
    """
    return api.create_response(request, {"error": "unauthorized"}, status=401)


@api.exception_handler(ValidationError)
def handle_validation_error(request: HttpRequest, exc: ValidationError) -> HttpResponse:
    """Ninja's default is `{"detail": [...]}`, which no frontend code path reads.

    The client renders `body.error` or falls back to a status-derived string, so
    a default-shaped validation failure reaches the user as "request failed
    (422)" — technically an error, practically useless. Collapsing to the first
    problem keeps the contract and says something actionable.
    """
    first: dict[str, Any] = exc.errors[0] if exc.errors else {}
    location = ".".join(str(p) for p in first.get("loc", ()) if p not in ("body", "payload"))
    message = first.get("msg", "invalid request")
    detail = f"{location}: {message}" if location else message
    return api.create_response(request, {"error": detail}, status=422)


@api.exception_handler(Http404)
def handle_404(request: HttpRequest, exc: Http404) -> HttpResponse:
    return api.create_response(request, {"error": "not found"}, status=404)


@api.exception_handler(Exception)
def handle_unexpected(request: HttpRequest, exc: Exception) -> HttpResponse:
    """The catch-all. The message is deliberately generic and the detail is
    logged, never returned: an unhandled exception's string routinely carries a
    query, a URL or a credential."""
    logger.exception("unhandled error serving %s", request.path)
    return api.create_response(request, {"error": "internal error"}, status=500)
