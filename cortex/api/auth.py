"""Resolving the caller.

In `foundation` there is one hardcoded development user, which is the whole of
the auth story for now. `identity-and-sources` replaces the body of
`current_user()` with the session/bearer authentication class; every handler
keeps working because the signature does not change, which is the reason this
is a function in its own module rather than two lines inlined into the chat
handler.
"""

from __future__ import annotations

from django.conf import settings
from django.http import HttpRequest

from cortex.models import User


def current_user(request: HttpRequest) -> User:
    """The user this request acts as.

    `get_or_create` rather than a fixture or a migration: a fresh clone with a
    fresh database has to answer its first `POST /api/chat` without anybody
    having run a seeding step first.
    """
    user, _ = User.objects.get_or_create(email=settings.DEV_USER_EMAIL)
    return user
