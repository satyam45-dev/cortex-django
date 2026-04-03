"""The four sign-in endpoints.

Hand-rolled rather than `django-allauth` because the three random values each
defend something different: state guards the callback request, PKCE guards the
code, and the nonce guards the ID token against replay from another login.
"""

from __future__ import annotations

import hmac
import logging
from urllib.parse import quote

from django.conf import settings
from django.db import transaction
from django.http import HttpRequest, HttpResponse, HttpResponseRedirect, JsonResponse
from ninja import Schema

from cortex import auth as oauth
from cortex.api.auth import current_user
from cortex.api.errors import BadRequest
from cortex.api.router import api
from cortex.keys.service import NoKeyError, build_key_service
from cortex.models import User

logger = logging.getLogger(__name__)

STATE_PARTS = 3


@api.get("/auth/google/login", url_name="google_login")
def google_login(request: HttpRequest) -> HttpResponse:
    """Mint state + PKCE + nonce, park them in one short-lived cookie, and send
    the browser to Google."""
    state = oauth.random_state()
    pkce = oauth.new_pkce()
    nonce = oauth.random_state()

    oidc = oauth.build_oidc()
    response = HttpResponseRedirect(oidc.login_url(state, pkce, nonce))
    # All three together: all are needed on the callback and none is secret
    # afterwards. Scoped to /api/auth so the Gmail connect cookie cannot collide.
    oauth.set_auth_cookie(
        response,
        request,
        oauth.STATE_COOKIE_NAME,
        oauth.StateCookie(state=state, verifier=pkce.verifier, third=nonce).encode(),
        oauth.STATE_COOKIE_PATH,
        max_age=int(oauth.STATE_TTL.total_seconds()),
    )
    return response


@api.get("/auth/google/callback", url_name="google_callback")
def google_callback(request: HttpRequest) -> HttpResponse:
    """State check, code exchange, ID-token verification, upsert, session."""
    # A missing state cookie has legitimate causes — a bookmarked callback URL,
    # a browser that ate the cookie — so it is instructions, not a 500.
    raw = request.COOKIES.get(oauth.STATE_COOKIE_NAME)
    if not raw:
        raise BadRequest("login state missing or expired — start again at /api/auth/google/login")

    parts = raw.split(".")
    if len(parts) != STATE_PARTS or not all(parts):
        return _cleared(request, _error(400, "login state malformed — start again"))
    state, verifier, nonce = parts
    if not hmac.compare_digest(state, request.GET.get("state", "")):
        return _cleared(request, _error(400, "login state mismatch — start again"))

    declined = request.GET.get("error", "")
    if declined:
        # The user declined consent, or Google refused. Their words, our page.
        return _cleared(request, _login_error(declined))
    code = request.GET.get("code", "")
    if not code:
        return _cleared(request, _error(400, "callback carried no code"))

    oidc = oauth.build_oidc()
    try:
        token = oidc.exchange(code, oauth.PKCE(verifier=verifier))
    except Exception:
        logger.exception("auth: code exchange failed")
        return _cleared(request, _error(502, "could not complete sign-in with Google"))

    try:
        claims = oidc.verify_id_token(token.id_token)
    except Exception:
        logger.exception("auth: id token rejected")
        return _cleared(request, _error(401, "sign-in token rejected"))
    # The token must echo this attempt's nonce: a valid token replayed from
    # another login (same client, same user) fails here.
    if not hmac.compare_digest(claims.nonce, nonce):
        logger.error("auth: id token nonce mismatch")
        return _cleared(request, _error(401, "sign-in token rejected"))

    email = claims.email.lower()
    if settings.AUTH_ALLOWED_EMAILS and email not in settings.AUTH_ALLOWED_EMAILS:
        # A named refusal, not a silent bounce: the person just authenticated
        # with Google successfully and needs to know this is an allowlist.
        return _cleared(request, _login_error("not_allowed"))

    user = _upsert(email, claims.sub, claims.name, claims.picture)
    oauth.login(request, user.id)
    return _cleared(request, HttpResponseRedirect(str(settings.FRONTEND_ORIGIN) + "/"))


def _upsert(email: str, google_sub: str, name: str, picture: str) -> User:
    """Conflict on **email**, not google_sub.

    A pre-existing row — the dev user, the eval user — gains its Google identity
    on first login instead of duplicating the account.
    """
    with transaction.atomic():
        user, _ = User.objects.get_or_create(email=email)
        User.objects.filter(pk=user.pk).update(google_sub=google_sub, name=name, avatar_url=picture)
        user.refresh_from_db()
    return user


class MeResponse(Schema):
    """Mirrors `Me` in the frozen contract.

    `name` and `avatar_url` are non-nullable: send `""`, never `null`. `provider`
    is omitted when no key is on file — that is what `exclude_none` below does.
    """

    email: str
    name: str
    avatar_url: str
    has_llm_key: bool
    provider: str | None = None


@api.get("/auth/me", response={200: MeResponse}, exclude_none=True, url_name="auth_me")
def auth_me(request: HttpRequest) -> MeResponse:
    """The one call the frontend needs to render the header and gate the chat
    input. A 401 here is the normal signed-out probe the login page makes, and
    the client deliberately does not bounce on it."""
    user = current_user(request)
    try:
        provider, _ = build_key_service().info(user.id)
    except NoKeyError:
        return MeResponse(
            email=user.email, name=user.name, avatar_url=user.avatar_url, has_llm_key=False
        )
    return MeResponse(
        email=user.email,
        name=user.name,
        avatar_url=user.avatar_url,
        has_llm_key=True,
        provider=provider,
    )


@api.post("/auth/logout", url_name="auth_logout")
def auth_logout(request: HttpRequest) -> HttpResponse:
    """Flush the session row; the session middleware expires the cookie with the
    attributes it was set with."""
    oauth.logout(request)
    return HttpResponse(status=204)


def _cleared(request: HttpRequest, response: HttpResponse) -> HttpResponse:
    """Expire the state cookie with the attributes it was set with. A cookie
    cleared with different ones is not cleared at all."""
    oauth.clear_auth_cookie(response, request, oauth.STATE_COOKIE_NAME, oauth.STATE_COOKIE_PATH)
    return response


def _error(status: int, message: str) -> JsonResponse:
    """The error contract, built here rather than raised: these responses also
    carry the cookie-clearing header."""
    return JsonResponse({"error": message}, status=status)


def _login_error(reason: str) -> HttpResponseRedirect:
    return HttpResponseRedirect(f"{settings.FRONTEND_ORIGIN}/login?error={quote(reason, safe='')}")
