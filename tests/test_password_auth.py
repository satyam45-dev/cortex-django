"""Email and password sign-in, compatible with the Go backend's hashes and links."""

from __future__ import annotations

import json
import logging
import re

import pytest
from django.test import Client
from django.test.utils import override_settings
from django.utils import timezone

from cortex.auth import password as pw
from cortex.auth.sessionstore import hash_token
from cortex.models import PasswordLink, Session, User, UserPassword

pytestmark = pytest.mark.django_db

# Made by the Go backend's auth.HashPassword("Go-made pass1!").
GO_HASH = "pbkdf2-sha256$600000$b8V5pRaWFG6oPVurL+FPwA$qG8Dlpx9HGeFW0jt9OSE9AtKdfD06Z+HuExr2mgbRH0"
GOOD = "Str0ng pass!"


@pytest.fixture(autouse=True)
def cheap_hashing(monkeypatch: pytest.MonkeyPatch) -> None:
    """The count travels with the hash, so a low one only makes tests fast."""
    monkeypatch.setattr(pw, "ITERATIONS", 1000)


def post(client: Client, path: str, body: dict[str, object]) -> tuple[int, dict[str, object]]:
    response = client.post(
        f"/api/auth/password/{path}", json.dumps(body), content_type="application/json"
    )
    return response.status_code, (response.json() if response.content else {})


def mail_link(client: Client, email: str, caplog: pytest.LogCaptureFixture) -> str:
    with caplog.at_level(logging.WARNING):
        assert post(client, "link", {"email": email})[0] == 204
    link = next(r.link for r in caplog.records if hasattr(r, "link"))  # type: ignore[attr-defined]
    match = re.search(r"token=([\w-]+)$", link)
    assert match
    return match.group(1)


# ---------------------------------------------------------------- hashing --


def test_a_go_made_hash_is_accepted_and_ours_is_in_gos_format() -> None:
    assert pw.check_password(GO_HASH, "Go-made pass1!")
    assert not pw.check_password(GO_HASH, "Go-made pass1?")
    ours = pw.hash_password(GOOD)
    assert re.fullmatch(r"pbkdf2-sha256\$1000\$[A-Za-z0-9+/]{22}\$[A-Za-z0-9+/]{43}", ours)
    assert pw.check_password(ours, GOOD)


@pytest.mark.parametrize(
    "stored", ["", "bcrypt$1$a$b", "pbkdf2-sha256$x$a$b", "pbkdf2-sha256$1$!!$b"]
)
def test_a_malformed_hash_never_matches(stored: str) -> None:
    assert not pw.check_password(stored, GOOD)


@pytest.mark.parametrize(
    ("candidate", "problem"),
    [
        ("Ab1!", "use at least 8 characters"),
        ("A" * 250 + "b1!éé", "use at most 256 characters"),
        ("        ", "a password can't be only spaces"),
        ("lower1!x", "add an uppercase letter"),
        ("UPPER1!X", "add a lowercase letter"),
        ("Nodigit!", "add a number"),
        ("NoSymbol1", "add a symbol, like ! or #"),
        (GOOD, ""),
    ],
)
def test_new_passwords_follow_gos_rules(candidate: str, problem: str) -> None:
    assert pw.password_problem(candidate) == problem


# ------------------------------------------------------------- the flow --


def test_a_mailed_link_creates_the_account_and_signs_in(
    client: Client, caplog: pytest.LogCaptureFixture
) -> None:
    token = mail_link(client, "New@Example.com", caplog)
    assert post(client, "set", {"token": token, "password": GOOD}) == (204, {})

    user = User.objects.get(email="new@example.com")
    assert pw.check_password(UserPassword.objects.get(user=user).hash, GOOD)
    assert client.get("/api/auth/me").status_code == 200
    # Single use.
    assert post(client, "set", {"token": token, "password": GOOD})[0] == 400


def test_setting_a_password_signs_out_every_other_session(
    client: Client, user: User, caplog: pytest.LogCaptureFixture
) -> None:
    Session.objects.create(
        user=user,
        token_hash=hash_token("x" * 43),
        expires_at=timezone.now() + timezone.timedelta(days=1),
    )
    token = mail_link(client, user.email, caplog)
    post(client, "set", {"token": token, "password": GOOD})
    assert not Session.objects.filter(token_hash=hash_token("x" * 43)).exists()


def test_a_second_link_within_a_minute_is_not_sent_but_looks_sent(
    client: Client, caplog: pytest.LogCaptureFixture
) -> None:
    mail_link(client, "a@example.com", caplog)
    assert post(client, "link", {"email": "a@example.com"}) == (204, {})
    assert PasswordLink.objects.filter(email="a@example.com").count() == 1


def test_a_weak_password_keeps_the_link_usable(
    client: Client, caplog: pytest.LogCaptureFixture
) -> None:
    token = mail_link(client, "a@example.com", caplog)
    assert post(client, "set", {"token": token, "password": "weak"}) == (
        400,
        {"error": "use at least 8 characters"},
    )
    assert post(client, "set", {"token": token, "password": GOOD})[0] == 204


def test_login_with_a_go_set_password(client: Client, user: User) -> None:
    UserPassword.objects.create(user=user, hash=GO_HASH)
    assert (
        post(client, "login", {"email": user.email.upper(), "password": "Go-made pass1!"})[0] == 204
    )
    assert client.get("/api/auth/me").status_code == 200


@pytest.mark.parametrize("email", ["dev@example.com", "nobody@example.com"])
def test_wrong_password_and_unknown_account_answer_alike(
    client: Client, user: User, email: str
) -> None:
    UserPassword.objects.create(user=user, hash=pw.hash_password(GOOD))
    assert post(client, "login", {"email": email, "password": "nope"}) == (
        401,
        {"error": "wrong email or password"},
    )


@pytest.mark.parametrize("email", ["", "Name <a@b.c>", "a@b.c, d@e.f", "no-at-sign"])
def test_only_a_bare_address_is_accepted(client: Client, email: str) -> None:
    assert post(client, "link", {"email": email}) == (400, {"error": "enter a valid email address"})


@override_settings(AUTH_ALLOWED_EMAILS=["only@example.com"])
def test_the_allowlist_applies(client: Client) -> None:
    assert post(client, "link", {"email": "other@example.com"}) == (403, {"error": "not_allowed"})


@override_settings(API_PUBLIC_URL="https://api.example", BREVO_API_KEY="", SMTP_ADDR="")
def test_a_deployed_server_without_mail_refuses_rather_than_logging_links(client: Client) -> None:
    assert post(client, "link", {"email": "a@example.com"})[0] == 503


@override_settings(BREVO_API_KEY="k", SMTP_FROM="noreply@example.com")
def test_a_failed_send_drops_the_link_so_a_retry_really_sends(
    client: Client, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cortex import mail

    def fail(*_: object) -> None:
        raise mail.MailError("down")

    monkeypatch.setattr("cortex.api.passwordviews.send_mail", fail)
    assert post(client, "link", {"email": "a@example.com"})[0] == 502
    assert not PasswordLink.objects.exists()


def test_the_html_mail_escapes_what_it_is_given() -> None:
    from cortex.mail import render_mail

    out = render_mail(origin="o", heading="<b>", intro="i", button="b", link="l?a=1&b=2", note="n")
    assert "&lt;b&gt;" in out and "l?a=1&amp;b=2" in out
