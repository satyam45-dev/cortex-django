"""The one path to `user_connections`.

Credentials go in as plaintext and come back out again; what nothing here may
ever see is the plaintext sitting in the row, so the ciphertext assertions are
the point rather than decoration.
"""

from __future__ import annotations

import pytest

from cortex.connections import (
    MODE_NONE,
    ConnectionService,
    GmailCredentials,
    JiraCredentials,
    NoConnectionError,
    NotionCredentials,
    gmail_can_send,
    mode,
    valid_source,
    validate_jira_base_url,
)
from cortex.connections.service import BASE_URL_HTTPS, BASE_URL_PLAIN, BASE_URL_SHAPE
from cortex.keys.cipher import UnusableCredentials, build_cipher
from cortex.models import User, UserConnection

pytestmark = pytest.mark.django_db

TOKEN = "atlassian-api-token-9f2c"
JIRA = JiraCredentials(base_url="https://demo.atlassian.net", email="a@b.test", api_token=TOKEN)


@pytest.fixture
def service() -> ConnectionService:
    return ConnectionService(build_cipher(), ["gmail", "jira", "notion"])


@pytest.fixture
def no_demo() -> ConnectionService:
    return ConnectionService(build_cipher(), [])


# ------------------------------------------------------------- round trip ----


def test_credentials_round_trip(service: ConnectionService, user: User) -> None:
    service.save(user.id, "jira", JIRA, {"site_url": JIRA.base_url})

    assert service.load(user.id, "jira", JiraCredentials) == JIRA


def test_the_stored_bytes_never_contain_the_token(service: ConnectionService, user: User) -> None:
    service.save(user.id, "jira", JIRA, {"site_url": JIRA.base_url})

    stored = bytes(UserConnection.objects.get(user=user, source="jira").credentials_ciphertext)
    assert TOKEN.encode() not in stored


def test_loading_a_source_with_nothing_stored_is_an_error(
    service: ConnectionService, user: User
) -> None:
    with pytest.raises(NoConnectionError):
        service.load(user.id, "notion", NotionCredentials)


def test_a_blob_that_no_longer_decrypts_is_unusable(service: ConnectionService, user: User) -> None:
    service.save(user.id, "notion", NotionCredentials(token="secret-t"), {})
    UserConnection.objects.filter(user=user, source="notion").update(
        credentials_ciphertext=b"not an envelope"
    )

    with pytest.raises(UnusableCredentials):
        service.load(user.id, "notion", NotionCredentials)


def test_a_credential_stored_before_scopes_existed_reads_as_no_send_scope(
    service: ConnectionService, user: User
) -> None:
    """An older blob has no `scopes` key at all, which must load rather than
    fail — and must read as "cannot send"."""
    cipher = build_cipher()
    UserConnection.objects.create(
        user=user,
        source="gmail",
        credentials_ciphertext=cipher.encrypt('{"refresh_token": "r-1"}'),
        identity={},
    )

    loaded = service.load(user.id, "gmail", GmailCredentials)
    assert loaded.refresh_token == "r-1"
    assert not gmail_can_send(loaded)


def test_an_unknown_source_is_refused(service: ConnectionService, user: User) -> None:
    with pytest.raises(ValueError, match="unknown source"):
        service.save(user.id, "slack", NotionCredentials(token="x"), {})


# ------------------------------------------------------------------ status ----


def test_the_listing_is_ordered_by_source(service: ConnectionService, user: User) -> None:
    service.save(user.id, "notion", NotionCredentials(token="t"), {})
    service.save(user.id, "jira", JIRA, {})
    service.save(user.id, "gmail", GmailCredentials(refresh_token="r"), {})

    assert [info.source for info in service.list(user.id)] == ["gmail", "jira", "notion"]


def test_the_listing_carries_identity_and_status_only(
    service: ConnectionService, user: User
) -> None:
    service.save(user.id, "jira", JIRA, {"site_url": JIRA.base_url, "account_name": "Satyam"})

    info = service.list(user.id)[0]
    assert info.status == "active"
    assert info.last_error == ""
    assert info.identity == {"site_url": JIRA.base_url, "account_name": "Satyam"}
    assert info.writes_enabled is False
    assert TOKEN not in repr(info)


def test_marking_an_error_keeps_the_row(service: ConnectionService, user: User) -> None:
    """Kept so the UI can say "reconnect" — an errored source is dropped from a
    run, never replaced by demo data."""
    service.save(user.id, "jira", JIRA, {})

    service.mark_error(user.id, "jira", "the token was revoked")

    info = service.list(user.id)[0]
    assert info.status == "error"
    assert info.last_error == "the token was revoked"


def test_reconnecting_clears_the_error_and_preserves_writes(
    service: ConnectionService, user: User
) -> None:
    service.save(user.id, "jira", JIRA, {})
    service.set_writes_enabled(user.id, "jira", True)
    service.mark_error(user.id, "jira", "the token was revoked")

    service.save(user.id, "jira", JIRA, {"site_url": JIRA.base_url})

    info = service.list(user.id)[0]
    assert info.status == "active"
    assert info.last_error == ""
    assert info.writes_enabled is True


def test_setting_writes_on_a_source_with_no_connection_is_an_error(
    service: ConnectionService, user: User
) -> None:
    with pytest.raises(NoConnectionError):
        service.set_writes_enabled(user.id, "gmail", True)


def test_delete_removes_the_connection(service: ConnectionService, user: User) -> None:
    service.save(user.id, "jira", JIRA, {})

    service.delete(user.id, "jira")

    assert service.list(user.id) == []
    with pytest.raises(NoConnectionError):
        service.delete(user.id, "jira")


def test_one_users_connection_is_not_anothers(
    service: ConnectionService, user: User, other_user: User
) -> None:
    service.save(other_user.id, "jira", JIRA, {})

    assert service.list(user.id) == []
    with pytest.raises(NoConnectionError):
        service.load(user.id, "jira", JiraCredentials)


# -------------------------------------------------------------------- mode ----


@pytest.mark.parametrize(
    ("count", "use_demo", "expected"),
    [(0, False, MODE_NONE), (0, True, "demo"), (2, False, "user"), (2, True, "demo")],
)
def test_mode(count: int, use_demo: bool, expected: str) -> None:
    assert mode(count, use_demo) == expected


def test_an_errored_connection_still_counts_as_a_connection(
    service: ConnectionService, user: User
) -> None:
    """User mode is all-or-nothing: a broken credential must never silently swap
    real sources for demo data."""
    service.save(user.id, "jira", JIRA, {})
    service.mark_error(user.id, "jira", "revoked")

    assert mode(len(service.list(user.id)), service.use_demo(user.id)) == "user"


def test_has_sources_follows_the_mode(service: ConnectionService, user: User) -> None:
    assert service.has_sources(user.id) is False

    service.set_use_demo(user.id, True)
    assert service.has_sources(user.id) is True

    service.set_use_demo(user.id, False)
    service.save(user.id, "jira", JIRA, {})
    assert service.has_sources(user.id) is True


def test_the_demo_toggle_buys_nothing_on_a_deployment_without_a_demo(
    no_demo: ConnectionService, user: User
) -> None:
    no_demo.set_use_demo(user.id, True)

    assert no_demo.demo_available() is False
    assert no_demo.demo_sources() == []
    assert no_demo.has_sources(user.id) is False


# ------------------------------------------------------------------ scopes ----


@pytest.mark.parametrize(
    ("scopes", "expected"),
    [
        ("https://www.googleapis.com/auth/gmail.send", True),
        (
            "https://www.googleapis.com/auth/gmail.readonly "
            "https://www.googleapis.com/auth/gmail.send openid",
            True,
        ),
        (
            "openid https://www.googleapis.com/auth/gmail.send "
            "https://www.googleapis.com/auth/gmail.readonly",
            True,
        ),
        ("https://www.googleapis.com/auth/gmail.readonly", False),
        ("", False),
        ("https://www.googleapis.com/auth/gmail.send.something", False),
    ],
)
def test_gmail_can_send(scopes: str, expected: bool) -> None:
    assert gmail_can_send(GmailCredentials(refresh_token="r", scopes=scopes)) is expected


# ---------------------------------------------------------------- base url ----


@pytest.mark.parametrize(
    "raw",
    ["https://demo.atlassian.net", "https://demo.atlassian.net/", "  https://demo.atlassian.net  "],
)
def test_a_site_url_is_normalised(raw: str) -> None:
    assert validate_jira_base_url(raw) == "https://demo.atlassian.net"


def test_loopback_is_exempt_from_the_https_rule() -> None:
    """Local development and the mocked-transport tests both run over plain
    HTTP against 127.0.0.1."""
    assert validate_jira_base_url("http://127.0.0.1:9") == "http://127.0.0.1:9"
    assert validate_jira_base_url("http://localhost:8080") == "http://localhost:8080"


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ("http://demo.atlassian.net", BASE_URL_HTTPS),
        ("ftp://demo.atlassian.net", BASE_URL_SHAPE),
        ("not a url", BASE_URL_SHAPE),
        ("", BASE_URL_SHAPE),
        ("https://user:pass@demo.atlassian.net", BASE_URL_PLAIN),
        ("https://demo.atlassian.net?next=http://169.254.169.254", BASE_URL_PLAIN),
        ("https://demo.atlassian.net#fragment", BASE_URL_PLAIN),
    ],
)
def test_a_url_the_server_must_not_fetch_is_refused(raw: str, message: str) -> None:
    with pytest.raises(ValueError, match=message[:30]):
        validate_jira_base_url(raw)


def test_valid_source() -> None:
    assert valid_source("jira") and valid_source("notion") and valid_source("gmail")
    assert not valid_source("mode")
    assert not valid_source("slack")
