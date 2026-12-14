"""Email and password sign-in: POST /api/auth/password/{login,link,set}."""

from __future__ import annotations

import logging
import re
import secrets
from datetime import timedelta
from urllib.parse import quote
from uuid import UUID

from django.conf import settings
from django.http import HttpRequest, HttpResponse
from django.utils import timezone

from cortex.api.body import decode_json
from cortex.api.errors import ApiError, BadRequest
from cortex.api.router import api
from cortex.auth.password import (
    MAX_LEN,
    check_no_password,
    check_password,
    hash_password,
    password_problem,
)
from cortex.auth.session import login
from cortex.auth.sessionstore import hash_token
from cortex.mail import MailError, mail_configured, render_mail, send_mail
from cortex.models import PasswordLink, Session, User, UserPassword

logger = logging.getLogger(__name__)

LINK_TTL = timedelta(hours=1)
LINK_COOLDOWN = timedelta(minutes=1)
# A bare address only: no display name, no list, no header tricks.
_BARE_EMAIL = re.compile(r'[^\s@<>(),;:"\[\]\\]+@[^\s@<>(),;:"\[\]\\]+')
NOTE = "It works once, for an hour. If you did not ask for it, ignore this email; nothing changes."


def _email(raw: object) -> str | None:
    email = raw.strip().lower() if isinstance(raw, str) else ""
    return email if _BARE_EMAIL.fullmatch(email) else None


def _check_allowed(email: str) -> None:
    if settings.AUTH_ALLOWED_EMAILS and email not in settings.AUTH_ALLOWED_EMAILS:
        raise ApiError(403, "not_allowed")


def _signed_in(request: HttpRequest, user_id: UUID) -> HttpResponse:
    login(request, user_id)
    return HttpResponse(status=204)


@api.post("/auth/password/login", url_name="auth_password_login")
def password_login(request: HttpRequest) -> HttpResponse:
    # ponytail: guessing is slowed only by the hash cost; add a per-address
    # failure counter if this sees real abuse.
    payload = decode_json(request)
    email, password = _email(payload.get("email")), payload.get("password")
    if (
        email is None
        or not isinstance(password, str)
        or not password
        or len(password.encode()) > MAX_LEN
    ):
        raise BadRequest("an email address and a password are required")
    _check_allowed(email)

    row = User.objects.filter(email=email).values_list("id", "userpassword__hash").first()
    if row is None or row[1] is None:
        # Same answer and timing for no account, no password and wrong password.
        check_no_password(password)
        raise ApiError(401, "wrong email or password")
    if not check_password(row[1], password):
        raise ApiError(401, "wrong email or password")
    return _signed_in(request, row[0])


@api.post("/auth/password/link", url_name="auth_password_link")
def password_link(request: HttpRequest) -> HttpResponse:
    """The answer is the same whether or not the address has an account."""
    email = _email(decode_json(request).get("email"))
    if email is None:
        raise BadRequest("enter a valid email address")
    _check_allowed(email)
    # Without a mail server the link is only logged: fine locally, a leak elsewhere.
    if not mail_configured() and settings.API_PUBLIC_URL:
        raise ApiError(503, "email sign-in is not set up on this server — sign in with Google")

    now = timezone.now()
    if PasswordLink.objects.filter(email=email, created_at__gt=now - LINK_COOLDOWN).exists():
        return HttpResponse(status=204)  # as if sent, so the cooldown reveals nothing

    token = secrets.token_urlsafe(32)
    token_hash = hash_token(token)
    PasswordLink.objects.create(token_hash=token_hash, email=email, expires_at=now + LINK_TTL)
    PasswordLink.objects.filter(expires_at__lte=now).delete()

    link = f"{settings.FRONTEND_ORIGIN}/login/reset?token={quote(token, safe='')}"
    if not mail_configured():
        logger.warning(
            "auth: no mail server configured; password link logged for local use",
            extra={"email": email, "link": link},
        )
        return HttpResponse(status=204)

    text = (
        "Open this link to set your Crossread password and sign in:\r\n\r\n"
        f"{link}\r\n\r\n{NOTE}\r\n"
    )
    body = render_mail(
        origin=str(settings.FRONTEND_ORIGIN),
        heading="Set your password",
        intro="Use the button below to set your Crossread password and sign in.",
        button="Set password",
        link=link,
        note=NOTE,
    )
    try:
        send_mail(email, "Set your Crossread password", text, body)
    except MailError:
        logger.exception("auth: send password link")
        # Drop the unsent link so it doesn't start the cooldown.
        PasswordLink.objects.filter(token_hash=token_hash).delete()
        raise ApiError(502, "could not send the email — try again in a minute") from None
    return HttpResponse(status=204)


@api.post("/auth/password/set", url_name="auth_password_set")
def password_set(request: HttpRequest) -> HttpResponse:
    """Spend a mailed link: set the password (creating the account if needed),
    revoke every other session and sign this one in."""
    payload = decode_json(request)
    password, token = payload.get("password"), payload.get("token")
    if not isinstance(password, str):
        password = ""
    if problem := password_problem(password):
        raise BadRequest(problem)
    if not isinstance(token, str) or not token:
        raise BadRequest("this link is incomplete — ask for a new one")
    hashed = hash_password(password)  # before spending the link, so a failure can't burn it

    token_hash = hash_token(token)
    live = PasswordLink.objects.filter(token_hash=token_hash, expires_at__gt=timezone.now())
    email = live.values_list("email", flat=True).first()
    # The delete is the claim: of two concurrent spends only one removes the row.
    if email is None or live.delete()[0] == 0:
        raise BadRequest("this link has expired or was already used — ask for a new one")
    PasswordLink.objects.filter(email=email).delete()
    _check_allowed(email)

    # ponytail: no transaction, as in Go; a failure midway leaves the link spent.
    user, _ = User.objects.get_or_create(email=email)
    UserPassword.objects.update_or_create(
        user_id=user.id, defaults={"hash": hashed, "updated_at": timezone.now()}
    )
    Session.objects.filter(user_id=user.id).delete()
    return _signed_in(request, user.id)
