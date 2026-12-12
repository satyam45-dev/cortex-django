"""Sessions are shared with the Go backend: same table, cookie and token format."""

from __future__ import annotations

import base64
import secrets
from datetime import timedelta

import pytest
from django.db import connection
from django.test import Client
from django.utils import timezone

from cortex.auth.sessionstore import SessionStore
from cortex.models import Session, User

pytestmark = pytest.mark.django_db

ME = "/api/auth/me"
COOKIE = "cortex_session"


def go_session(user: User, *, expires_in: timedelta = timedelta(days=30)) -> str:
    """A session exactly as the Go backend writes one; returns the cookie value."""
    token = base64.urlsafe_b64encode(secrets.token_bytes(32)).rstrip(b"=").decode()
    with connection.cursor() as cur:
        cur.execute(
            "INSERT INTO sessions (user_id, token_hash, expires_at) "
            "VALUES (%s, sha256(convert_to(%s, 'UTF8')), now() + %s)",
            [user.id, token, expires_in],
        )
    return token


def client_with(token: str) -> Client:
    client = Client()
    client.cookies[COOKIE] = token
    return client


def test_a_session_the_go_backend_issued_signs_you_in_here(user: User) -> None:
    response = client_with(go_session(user)).get(ME)
    assert response.status_code == 200
    assert response.json()["email"] == user.email


def test_an_expired_go_session_is_refused(user: User) -> None:
    token = go_session(user, expires_in=timedelta(seconds=-1))
    assert client_with(token).get(ME).status_code == 401


def test_an_unknown_token_is_refused(db: None) -> None:
    assert client_with("x" * 43).get(ME).status_code == 401


def test_a_session_issued_here_is_one_the_go_backend_would_find(user: User) -> None:
    store = SessionStore()
    store.cycle_key()
    store["cortex_user_id"] = str(user.id)
    store.save()
    token = store.session_key or ""

    # Go's format: base64url of 32 random bytes, no padding.
    assert len(token) == 43
    assert len(base64.urlsafe_b64decode(token + "=")) == 32
    with connection.cursor() as cur:
        cur.execute(
            "SELECT user_id FROM sessions "
            "WHERE token_hash = sha256(convert_to(%s, 'UTF8')) AND expires_at > now()",
            [token],
        )
        assert cur.fetchone() == (user.id,)


def test_signing_out_here_revokes_the_session_for_both_backends(user: User) -> None:
    token = go_session(user)
    client = client_with(token)

    assert client.post("/api/auth/logout").status_code == 204
    assert not Session.objects.exists()
    assert client_with(token).get(ME).status_code == 401


def test_an_anonymous_visit_stores_nothing(db: None) -> None:
    Client().get(ME)
    assert not Session.objects.exists()


def test_last_seen_is_touched_at_most_every_five_minutes(user: User) -> None:
    token = go_session(user)
    stale = timezone.now() - timedelta(minutes=6)
    Session.objects.update(last_seen_at=stale)

    client_with(token).get(ME)
    touched = Session.objects.get().last_seen_at
    assert touched > stale

    client_with(token).get(ME)
    assert Session.objects.get().last_seen_at == touched


def test_signing_in_sweeps_expired_sessions(user: User, other_user: User) -> None:
    go_session(other_user, expires_in=timedelta(seconds=-1))
    store = SessionStore()
    store.cycle_key()
    store["cortex_user_id"] = str(user.id)
    store.save()
    store.clear_expired()
    assert list(Session.objects.values_list("user_id", flat=True)) == [user.id]
