"""Where the attributes of every auth cookie this server sets are decided.

One place, because the four cookies have to agree: a cookie cleared with
different attributes than it was set with is **not cleared at all**, and browsers
reject `SameSite=None` unless `Secure` is also set — so deciding them together is
what keeps that pair valid.
"""

from __future__ import annotations

from typing import Literal

from django.conf import settings
from django.http import HttpRequest, HttpResponse

SameSite = Literal["Lax", "None"]


def cookie_attrs(request: HttpRequest) -> tuple[bool, SameSite]:
    """The `Secure` and `SameSite` every auth cookie in this deployment carries.

    `Secure` has to be **told, not inferred**: behind a platform proxy TLS ends
    at the edge and the request arrives as plain HTTP, so `is_secure()` is false
    even though the browser is on https. Inferring from it alone produces a
    non-`Secure` cookie on a public site, which is both wrong and fatal to
    `SameSite=None`.
    """
    secure = request.is_secure() or bool(settings.SESSION_COOKIE_SECURE)
    return secure, "None" if settings.SESSION_COOKIE_CROSS_SITE else "Lax"


def set_auth_cookie(
    response: HttpResponse, request: HttpRequest, name: str, value: str, path: str, max_age: int
) -> None:
    """Set a short-lived flow cookie. `HttpOnly` keeps scripts on any origin from
    reading it."""
    secure, samesite = cookie_attrs(request)
    response.set_cookie(
        name,
        value,
        max_age=max_age,
        path=path,
        httponly=True,
        secure=secure,
        samesite=samesite,
    )


def clear_auth_cookie(response: HttpResponse, request: HttpRequest, name: str, path: str) -> None:
    """Expire a cookie with the attributes it was set with."""
    set_auth_cookie(response, request, name, "", path, max_age=0)
