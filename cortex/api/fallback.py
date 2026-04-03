"""Project-level 404 and 500 handlers.

Ninja's handlers only cover URLs that reach an operation; anything else gets
Django's own HTML page. This service has no HTML clients, and an HTML body is
not a different-looking error — it is a JSON decode failure in the API client.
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
