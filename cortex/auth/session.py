"""Sign-in state, through Django's session API."""

from __future__ import annotations

from uuid import UUID

from django.conf import settings
from django.http import HttpRequest

SESSION_USER_KEY = "cortex_user_id"


def login(request: HttpRequest, user_id: UUID) -> None:
    """Sign a user in, **cycling the session key first**."""
    request.session.cycle_key()
    request.session[SESSION_USER_KEY] = str(user_id)
    request.session.set_expiry(settings.SESSION_COOKIE_AGE)
    request.session.clear_expired()


def logout(request: HttpRequest) -> None:
    """Revoke the session row and let the middleware expire the cookie with the
    attributes it was set with."""
    request.session.flush()


def session_user_id(request: HttpRequest) -> UUID | None:
    """The signed-in user's id, or None. Unknown, revoked and expired sessions
    are indistinguishable here by design."""
    raw = request.session.get(SESSION_USER_KEY)
    if not isinstance(raw, str):
        return None
    try:
        return UUID(raw)
    except ValueError:
        return None
