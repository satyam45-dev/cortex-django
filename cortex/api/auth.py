"""Resolving the caller: a session cookie, or the one static bearer token.

Ports `internal/api/authmiddleware.go`, as a Ninja auth callable on the API
instance rather than as middleware — Ninja resolves auth per operation and parks
the result on `request.auth`, which is where `current_user` reads it from.

**CSRF posture (deliberate, and written down so a reviewer finds the reasoning
before "fixing" it).** This API is called cross-origin by a browser carrying a
session cookie and has **no CSRF token**. Django's `CsrfViewMiddleware` must not
guard `/api/*`, and the auth must be this custom cookie-reading callable rather
than a DRF-style `SessionAuthentication`. The defence is two-part:

1. CORS grants exactly **one** origin — no wildcard, no reflection — so no other
   site can read a response.
2. **Every mutating endpoint requires `Content-Type: application/json`**, which
   disqualifies the request from being a CORS-"simple" request and forces a
   preflight that a disallowed origin fails.

That second half is a per-endpoint requirement, not a middleware: it is the
`require_json` call at the top of each mutating handler.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
from dataclasses import dataclass
from uuid import UUID

from django.conf import settings
from django.http import HttpRequest

from cortex.api.errors import ApiError
from cortex.auth import session_user_id
from cortex.models import User

logger = logging.getLogger(__name__)

# These two exist to create what this checks for.
EXEMPT_PATHS = frozenset({"/api/auth/google/login", "/api/auth/google/callback"})

BEARER_PREFIX = "Bearer "

NIL_UUID = UUID(int=0)


@dataclass(frozen=True)
class AuthUser:
    """The caller, as every handler sees them."""

    id: UUID
    email: str
    name: str = ""
    avatar_url: str = ""
    is_admin: bool = False
    # Authenticated with the static operator token: admin, but NOT a person.
    # Write approvals need a person, so the distinction is modelled here rather
    # than inferred from is_admin later.
    is_machine: bool = False


# Handed to the two sign-in endpoints and to preflights, neither of which reads
# it. A nil id rather than a real one, so a handler that did read it fails a
# queryset rather than acting as somebody.
ANONYMOUS = AuthUser(id=NIL_UUID, email="")


class CortexAuth:
    """The Ninja auth callable. Returns the caller, or None for a 401."""

    def __call__(self, request: HttpRequest) -> AuthUser | None:
        # CORS answers preflights before this runs; the guard is belt-and-braces
        # for a future reordering, because a 401 to OPTIONS breaks every browser
        # call at once.
        if request.method == "OPTIONS":
            return ANONYMOUS
        if request.path in EXEMPT_PATHS:
            return ANONYMOUS

        header = request.headers.get("Authorization", "")
        if header:
            # Bearer only, never falling back to the cookie: a caller who
            # presented a credential gets it judged.
            return _bearer(header)
        return _session(request)


def _bearer(header: str) -> AuthUser | None:
    """Admit the one static operator token — the credential `make index` and
    scripts carry."""
    if not header.startswith(BEARER_PREFIX):
        return None
    token = header[len(BEARER_PREFIX) :]
    configured = str(settings.AUTH_API_TOKEN)
    # An empty AUTH_API_TOKEN disables bearer auth entirely: the comparison can
    # never succeed because an empty presented token fails the check above.
    if not configured or not token:
        return None
    # Hash both sides first: compare_digest short-circuits on unequal lengths,
    # and hashing removes the length signal entirely.
    if not hmac.compare_digest(
        hashlib.sha256(token.encode()).digest(), hashlib.sha256(configured.encode()).digest()
    ):
        return None

    user, _ = User.objects.get_or_create(email=str(settings.DEV_USER_EMAIL))
    return AuthUser(id=user.id, email=user.email, is_admin=True, is_machine=True)


def _session(request: HttpRequest) -> AuthUser | None:
    """Admit a valid session cookie. Unknown, revoked and expired sessions are
    indistinguishable by design."""
    user_id = session_user_id(request)
    if user_id is None:
        return None
    user = User.objects.filter(id=user_id).first()
    if user is None:
        return None
    return AuthUser(
        id=user.id,
        email=user.email,
        # Non-nullable strings in the contract: send "", never null.
        name=user.name or "",
        avatar_url=user.avatar_url or "",
        is_admin=user.email.lower() in settings.ADMIN_EMAILS,
    )


def current_user(request: HttpRequest) -> AuthUser:
    """The user this request acts as.

    Ninja has already run `CortexAuth` and parked the result on the request; a
    handler reached without one is a wiring mistake, not an unauthenticated
    caller, so it is a 500 rather than a 401.
    """
    user = getattr(request, "auth", None)
    if not isinstance(user, AuthUser):
        raise ApiError(500, "internal error")
    return user


def require_admin(request: HttpRequest) -> AuthUser:
    """The admin gate: the bearer token qualifies, and so does a session whose
    email is in ADMIN_EMAILS."""
    user = current_user(request)
    if not user.is_admin:
        raise ApiError(403, "admin access required")
    return user
