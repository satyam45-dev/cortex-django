"""CORS, hand-rolled.

Not `django-cors-headers`, and the reason is the policy rather than the
dependency count: this API admits exactly one origin, by exact string match, with
no wildcards, no regexes, no reflection of the request's own Origin, and no
per-route variation beyond a single exemption. Everything a CORS library exists
to make easy — origin lists, patterns, reflecting request headers — is precisely
what this API must never do, because `Access-Control-Allow-Credentials: true`
alongside a reflected origin hands every website the user's session.

Ports the CORS half of `internal/api/middleware.go`.
"""

from __future__ import annotations

from collections.abc import Callable

from django.conf import settings
from django.http import HttpRequest, HttpResponse

# Never granted, even from the allowed origin: there is no admin UI, so a
# passing preflight would only let any dev server queue paid crawls.
EXEMPT_PATHS = frozenset({"/api/admin/index"})

ALLOW_METHODS = "GET, POST, PUT, DELETE, OPTIONS"

# Not CORS-safelisted, and EventSource sends it on reconnect — without it a
# dropped stream can never resume cross-origin.
ALLOW_HEADERS = "Content-Type, Last-Event-ID"

# Ten minutes: long enough that the preflight is not paid on every POST, short
# enough that a policy change lands the same day it ships.
MAX_AGE = "600"


class CorsMiddleware:
    """Grants the one configured frontend origin, and nobody else."""

    def __init__(self, get_response: Callable[[HttpRequest], HttpResponse]) -> None:
        self.get_response = get_response

    def __call__(self, request: HttpRequest) -> HttpResponse:
        origin = request.headers.get("Origin", "")
        allowed = settings.FRONTEND_ORIGIN
        path = request.path

        # Empty FRONTEND_ORIGIN must mean "no CORS", not "match a missing Origin".
        granted = bool(allowed) and origin == allowed and path not in EXEMPT_PATHS

        if request.method == "OPTIONS":
            # 204 without allow headers is how a preflight is refused: the browser
            # fails the real request and the view never runs.
            response: HttpResponse = HttpResponse(status=204)
        else:
            response = self.get_response(request)

        # Unconditional: whether the CORS headers appear depends on the request's
        # Origin, so a cache must not serve one origin's response to another.
        response.headers["Vary"] = self._append_vary(response.headers.get("Vary"), "Origin")

        if granted:
            response.headers["Access-Control-Allow-Origin"] = allowed
            response.headers["Access-Control-Allow-Methods"] = ALLOW_METHODS
            # Safe only because the origin above is a single exact match — credentials
            # plus a reflected origin would hand every site the user's session.
            response.headers["Access-Control-Allow-Credentials"] = "true"
            response.headers["Access-Control-Allow-Headers"] = ALLOW_HEADERS
            response.headers["Access-Control-Max-Age"] = MAX_AGE

        return response

    @staticmethod
    def _append_vary(existing: str | None, value: str) -> str:
        if not existing:
            return value
        parts = [p.strip() for p in existing.split(",") if p.strip()]
        if value.lower() not in {p.lower() for p in parts}:
            parts.append(value)
        return ", ".join(parts)
