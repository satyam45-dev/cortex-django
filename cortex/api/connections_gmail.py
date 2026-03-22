"""Connecting a Gmail mailbox, and the one place `gmail.send` is ever requested.

Ports `internal/api/connections_gmail.go`. This is incremental authorization:
sign-in is a separate flow and stays untouched. `access_type=offline` plus
`prompt=consent` make Google return a refresh token, which is the credential
this connection stores; there is no nonce because this flow issues no ID token,
and identity comes from the mailbox's own profile endpoint instead.
"""

from __future__ import annotations

import hmac
import logging
from urllib.parse import quote

from django.conf import settings
from django.http import HttpRequest, HttpResponse, HttpResponseRedirect, JsonResponse

from cortex import auth as oauth
from cortex.api.auth import current_user
from cortex.api.errors import BadRequest
from cortex.api.router import api
from cortex.connections import (
    SOURCE_GMAIL,
    GmailCredentials,
    build_connection_service,
    gmail_can_send,
)
from cortex.connections.gmail import validate_gmail
from cortex.tools.gmail import SCOPE_READONLY, SCOPE_SEND, Token

logger = logging.getLogger(__name__)

# What a connect flow is asking Google for. Carried IN THE COOKIE rather than
# inferred at the callback, for the same reason the PKCE verifier is: the
# callback must not be talked into a broader grant than the request that started
# it. A user who clicked "connect" cannot come back holding send permission
# because a crafted callback URL said so.
INTENT_READ = "read"
INTENT_WRITE = "write"

MIN_STATE_PARTS = 2
MAX_STATE_PARTS = 3


@api.get("/connections/gmail/connect", url_name="gmail_connect")
def gmail_connect(request: HttpRequest) -> HttpResponse:
    """Send the browser to Google's consent screen.

    `gmail.readonly` always; `gmail.send` only with `?writes=1`, which the page
    sends when a user turns writes on and never as part of connecting — so the
    permission to send mail as somebody is asked for at the moment they ask for
    it, in a screen that names it.
    """
    state = oauth.random_state()
    pkce = oauth.new_pkce()

    intent = INTENT_READ
    scopes = [SCOPE_READONLY]
    if request.GET.get("writes") == "1":
        intent = INTENT_WRITE
        # Both scopes, not just send: Google's grant REPLACES the previous one
        # for this client, so asking for send alone would produce a token that
        # can send mail and no longer read it.
        scopes = [SCOPE_READONLY, SCOPE_SEND]

    url = oauth.google_client().auth_code_url(
        redirect_uri=oauth.connect_redirect_uri(),
        state=state,
        scopes=scopes,
        pkce=pkce,
        extra={"access_type": "offline", "prompt": "consent"},
    )
    response = HttpResponseRedirect(url)
    oauth.set_auth_cookie(
        response,
        request,
        oauth.CONNECT_STATE_COOKIE_NAME,
        oauth.StateCookie(state=state, verifier=pkce.verifier, third=intent).encode(),
        oauth.CONNECT_STATE_COOKIE_PATH,
        max_age=int(oauth.STATE_TTL.total_seconds()),
    )
    return response


@api.get("/connections/gmail/callback", url_name="gmail_callback")
def gmail_callback(request: HttpRequest) -> HttpResponse:
    """State check, code exchange requiring a refresh token, live mailbox
    validation, encrypted store."""
    user = current_user(request)

    raw = request.COOKIES.get(oauth.CONNECT_STATE_COOKIE_NAME)
    if not raw:
        raise BadRequest("connect state missing or expired — start again from the Connections page")

    parts = raw.split(".")
    if not MIN_STATE_PARTS <= len(parts) <= MAX_STATE_PARTS or not (parts[0] and parts[1]):
        return _cleared(request, _error(400, "connect state malformed — start again"))
    state, verifier = parts[0], parts[1]
    # A two-part cookie is an older flow still in flight. Defaulting to the
    # narrower intent is the only safe direction to be wrong in.
    intent = (
        INTENT_WRITE if len(parts) == MAX_STATE_PARTS and parts[2] == INTENT_WRITE else INTENT_READ
    )

    if not hmac.compare_digest(state, request.GET.get("state", "")):
        return _cleared(request, _error(400, "connect state mismatch — start again"))

    declined = request.GET.get("error", "")
    if declined:
        # The user declined consent, or Google refused. Their words, our page.
        return _cleared(request, _connections(f"error={quote(declined, safe='')}"))
    code = request.GET.get("code", "")
    if not code:
        return _cleared(request, _error(400, "callback carried no code"))

    try:
        token = oauth.google_client().exchange_code(
            code=code,
            redirect_uri=oauth.connect_redirect_uri(),
            pkce=oauth.PKCE(verifier=verifier),
            require_refresh_token=True,
        )
    except oauth.NoRefreshTokenError:
        # Google only re-issues one with prompt=consent, which we send — so a
        # previous grant is lingering, and the fix is on their Google account.
        logger.error("connections: gmail exchange returned no refresh token")
        return _cleared(request, _connections("error=no_refresh_token"))
    except Exception:
        logger.exception("connections: gmail code exchange failed")
        return _cleared(request, _error(502, "could not complete the Gmail connection with Google"))

    gmail_token = Token(
        refresh_token=token.refresh_token,
        access_token=token.access_token,
        token_type=token.token_type,
        expiry=token.expiry,
        scope=token.scope,
    )
    try:
        mailbox = validate_gmail(gmail_token)
    except Exception:
        logger.exception("connections: gmail mailbox validation failed")
        return _cleared(request, _connections("error=gmail_validation_failed"))

    service = build_connection_service()
    # The scopes Google actually GRANTED, not what was asked for: a consent
    # screen lets a user tick some boxes and not others.
    credentials = GmailCredentials(refresh_token=token.refresh_token, scopes=token.scope)
    service.save(user.id, SOURCE_GMAIL, credentials, {"email": mailbox})

    can_send = gmail_can_send(credentials)
    # Both outcomes are set explicitly, because `save` resets writes_enabled to
    # its default only for a brand-new row.
    if intent == INTENT_WRITE:
        if not can_send:
            logger.warning("connections: gmail write consent completed without the send scope")
            return _cleared(request, _connections("error=gmail_send_not_granted"))
        service.set_writes_enabled(user.id, SOURCE_GMAIL, True)
        return _cleared(request, _connections("writes_enabled=gmail"))

    if not can_send:
        # A plain reconnect replaces the previous grant, so a connection that
        # could send a moment ago may no longer be able to; left true, the page
        # would promise a capability no run ever registers.
        service.set_writes_enabled(user.id, SOURCE_GMAIL, False)
    return _cleared(request, _connections("connected=gmail"))


def _cleared(request: HttpRequest, response: HttpResponse) -> HttpResponse:
    """Expire the connect cookie with the attributes it was set with. One
    cleared with different ones is not cleared at all."""
    oauth.clear_auth_cookie(
        response, request, oauth.CONNECT_STATE_COOKIE_NAME, oauth.CONNECT_STATE_COOKIE_PATH
    )
    return response


def _error(status: int, message: str) -> JsonResponse:
    """The error contract, built rather than raised: these responses also carry
    the cookie-clearing header."""
    return JsonResponse({"error": message}, status=status)


def _connections(query: str) -> HttpResponseRedirect:
    """Back to the Connections page with a query it renders as a banner."""
    return HttpResponseRedirect(f"{settings.FRONTEND_ORIGIN}/connections?{query}")
