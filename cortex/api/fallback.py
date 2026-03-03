"""Project-level 404 and 500 handlers.

Ninja's exception handlers cover everything that reaches an operation, but a URL
that matches no route at all never gets that far: Django resolves it, fails, and
renders its own HTML page. This service has no HTML pages — `TEMPLATES` is
empty and every client of it is a fetch call — so an HTML body is not a
different-looking error, it is one the frontend's API client cannot read at all:
it parses `body.error` and would instead hit a JSON decode failure.
"""

from __future__ import annotations

from django.http import HttpRequest, JsonResponse


def not_found(request: HttpRequest, exception: Exception | None = None) -> JsonResponse:
    return JsonResponse({"error": "not found"}, status=404)


def server_error(request: HttpRequest) -> JsonResponse:
    """The last resort, for a failure that escaped Ninja — middleware, say.

    Generic on purpose: whatever produced it was not classified, so its string
    cannot be assumed safe to show.
    """
    return JsonResponse({"error": "internal error"}, status=500)
