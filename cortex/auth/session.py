"""Sign-in state, carried in Django's own sessions.

`django.contrib.sessions` with the database backend is the same design as the Go
`sessions` table — a server-side revocable row with a hashed key in the cookie —
so the half worth porting is the OIDC dance, not this. The Go table's 30-day TTL
is `SESSION_COOKIE_AGE`, and expired-row sweeping is `manage.py clearsessions`
rather than opportunistic work at login.
"""

from __future__ import annotations

from uuid import UUID

from django.conf import settings
from django.http import HttpRequest

SESSION_USER_KEY = "cortex_user_id"


def login(request: HttpRequest, user_id: UUID) -> None:
    """Sign a user in, **cycling the session key first**.

    Without the cycle, a session id an attacker planted in the victim's browser
    before sign-in is still valid after it — session fixation. Cycling issues a
    new key and deletes the old row, so the planted id authenticates nobody.
    """
    request.session.cycle_key()
    request.session[SESSION_USER_KEY] = str(user_id)
    request.session.set_expiry(settings.SESSION_COOKIE_AGE)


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
