"""Project-level 404 and 500 handlers."""

from __future__ import annotations

from django.http import HttpRequest, JsonResponse


def not_found(request: HttpRequest, exception: Exception | None = None) -> JsonResponse:
    return JsonResponse({"error": "not found"}, status=404)


def server_error(request: HttpRequest) -> JsonResponse:
    """The last resort, for a failure that escaped Ninja — middleware, say."""
    return JsonResponse({"error": "internal error"}, status=500)
