"""The fail-fast configuration loader.

The behaviour under test is the one the Go original's comment argues for:
reporting one missing variable per restart turns first-run setup into a guessing
loop, so the loader collects every failure and raises once.

These tests reload `config.settings.base` under a substituted environment. The
`.env` loader is stubbed out while they do, because it fills missing variables
from the file on disk with `setdefault` — which is exactly right in production
and would make "this variable is missing" untestable here.
"""

from __future__ import annotations

import importlib
import os
import sys
from collections.abc import Iterator
from datetime import timedelta
from types import ModuleType
from unittest import mock

import pytest
from django.core.exceptions import ImproperlyConfigured

import config.settings.base as base_settings

# The minimum that loads cleanly. Anything a test wants to be missing is removed
# from a copy of this, so each case differs from a valid load by one variable.
VALID_ENV = {
    "DJANGO_SECRET_KEY": "not-a-real-secret",
    "DATABASE_URL": "postgres://u:p@localhost:5432/db",
    "LLM_KEY_ENCRYPTION_SECRET": "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=",
}


def load_base(environ: dict[str, str]) -> ModuleType:
    """Re-execute the settings module against `environ`."""
    with (
        mock.patch.dict(os.environ, environ, clear=True),
        mock.patch("config.settings.dotenv.load_dotenv"),
    ):
        return importlib.reload(base_settings)


@pytest.fixture(autouse=True)
def restore_base_settings() -> Iterator[None]:
    """Put the module back the way the rest of the suite expects it.

    Reloading is a module-level side effect. Without this, a test that loaded a
    deliberately broken configuration would leave the broken module in
    `sys.modules` for everything that runs after it.
    """
    yield
    importlib.reload(base_settings)


def test_every_missing_required_variable_is_reported_at_once() -> None:
    module = load_base({"LLM_KEY_ENCRYPTION_SECRET": VALID_ENV["LLM_KEY_ENCRYPTION_SECRET"]})

    with pytest.raises(ImproperlyConfigured) as raised:
        module.raise_for_errors()

    message = str(raised.value)
    assert "DJANGO_SECRET_KEY" in message
    assert "DATABASE_URL" in message


def test_defaults_apply_when_a_variable_is_absent() -> None:
    module = load_base(dict(VALID_ENV))

    module.raise_for_errors()
    assert module.LLM_MODEL == "gpt-4o"
    assert module.FRONTEND_ORIGIN == "http://localhost:3000"
    assert module.PENDING_RUN_TIMEOUT == timedelta(minutes=5)
    assert module.MAX_ITERATIONS == 12


def test_configured_values_override_the_defaults() -> None:
    module = load_base(
        {
            **VALID_ENV,
            "LLM_MODEL": "gpt-5",
            "PENDING_RUN_TIMEOUT": "90s",
            "DJANGO_ALLOWED_HOSTS": "cortex.example.com, localhost ,",
        }
    )

    module.raise_for_errors()
    assert module.LLM_MODEL == "gpt-5"
    assert module.PENDING_RUN_TIMEOUT == timedelta(seconds=90)
    # Trimmed, and the trailing empty entry dropped rather than becoming "".
    assert module.ALLOWED_HOSTS == ["cortex.example.com", "localhost"]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("24h", timedelta(hours=24)),
        ("15m", timedelta(minutes=15)),
        ("90s", timedelta(seconds=90)),
        ("500ms", timedelta(milliseconds=500)),
    ],
)
def test_env_duration_parses_go_style_units(raw: str, expected: timedelta) -> None:
    module = load_base({**VALID_ENV, "ACTION_TTL": raw})

    module.raise_for_errors()
    assert module.ACTION_TTL == expected


def test_unparseable_duration_is_a_reported_failure() -> None:
    module = load_base({**VALID_ENV, "ACTION_TTL": "a while"})

    with pytest.raises(ImproperlyConfigured) as raised:
        module.raise_for_errors()
    assert "ACTION_TTL" in str(raised.value)


@pytest.mark.parametrize(
    "secret",
    [
        # 31 bytes of base64 — one short, which is the length a hand-trimmed
        # value lands on and the one that would otherwise fail later as an
        # authentication-tag mismatch, reading like data corruption.
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
        "not base64 at all!!",
    ],
)
def test_encryption_secret_must_decode_to_thirty_two_bytes(secret: str) -> None:
    module = load_base({**VALID_ENV, "LLM_KEY_ENCRYPTION_SECRET": secret})

    with pytest.raises(ImproperlyConfigured) as raised:
        module.raise_for_errors()
    assert "LLM_KEY_ENCRYPTION_SECRET" in str(raised.value)


def test_encryption_secret_accepts_both_the_hex_and_base64_encodings() -> None:
    """The two backends must derive the same key bytes from the same string.

    The Go implementation takes 64 hex characters; this repo documents base64.
    Both have to decode to the same 32 bytes, or a credential written by one
    backend cannot be decrypted by the other.
    """
    hex_key = "00" * 32
    module = load_base({**VALID_ENV, "LLM_KEY_ENCRYPTION_SECRET": hex_key})
    module.raise_for_errors()
    assert module.LLM_KEY_ENCRYPTION_SECRET == bytes(32)

    module = load_base(
        {**VALID_ENV, "LLM_KEY_ENCRYPTION_SECRET": VALID_ENV["LLM_KEY_ENCRYPTION_SECRET"]}
    )
    module.raise_for_errors()
    assert module.LLM_KEY_ENCRYPTION_SECRET == bytes(32)


def test_production_settings_refuse_to_import_with_debug_on() -> None:
    """`prod.py` must not merely default DEBUG off — it must refuse the setting.

    Imported inside the patched environment rather than at the top of the file:
    the module raises on import by design, so importing it the ordinary way
    would fail collection instead of asserting anything.
    """
    load_base({**VALID_ENV, "DJANGO_DEBUG": "true"})
    sys.modules.pop("config.settings.prod", None)
    try:
        with (
            mock.patch.dict(os.environ, {**VALID_ENV, "DJANGO_DEBUG": "true"}, clear=True),
            mock.patch("config.settings.dotenv.load_dotenv"),
            pytest.raises(ImproperlyConfigured, match="DJANGO_DEBUG"),
        ):
            importlib.import_module("config.settings.prod")
    finally:
        sys.modules.pop("config.settings.prod", None)


def test_production_settings_require_a_secure_session_cookie() -> None:
    """A SameSite=None cookie without Secure is dropped by every browser, which
    presents as "login is broken" rather than as a cookie policy — so the
    setting is refused at import instead of failing silently at runtime."""
    load_base(dict(VALID_ENV))
    sys.modules.pop("config.settings.prod", None)
    try:
        with (
            mock.patch.dict(
                os.environ, {**VALID_ENV, "SESSION_COOKIE_SECURE": "false"}, clear=True
            ),
            mock.patch("config.settings.dotenv.load_dotenv"),
            pytest.raises(ImproperlyConfigured, match="SESSION_COOKIE_SECURE"),
        ):
            importlib.import_module("config.settings.prod")
    finally:
        sys.modules.pop("config.settings.prod", None)


# ------------------------------------------------------- demo source pins --


def test_a_partly_configured_jira_is_refused() -> None:
    """Half a credential authenticates nothing, and the failure would otherwise
    surface as a 401 on the first tool call rather than at boot."""
    module = load_base({**VALID_ENV, "JIRA_BASE_URL": "https://demo.atlassian.net"})

    with pytest.raises(ImproperlyConfigured) as caught:
        module.raise_for_errors()
    assert "JIRA_EMAIL, JIRA_API_TOKEN must be set too" in str(caught.value)


def test_demo_jira_without_project_pins_is_refused() -> None:
    module = load_base(
        {
            **VALID_ENV,
            "JIRA_BASE_URL": "https://demo.atlassian.net",
            "JIRA_EMAIL": "demo@example.test",
            "JIRA_API_TOKEN": "token",
        }
    )

    assert module.DEMO_JIRA is True
    with pytest.raises(ImproperlyConfigured, match="JIRA_PROJECTS is required with demo Jira"):
        module.raise_for_errors()


def test_demo_gmail_without_a_query_scope_is_refused() -> None:
    """The demo mailbox is a real person's, so an empty pin is a safety hole
    rather than a wider default."""
    module = load_base({**VALID_ENV, "GMAIL_TOKEN_JSON": '{"refresh_token": "r"}'})

    assert module.DEMO_GMAIL is True
    with pytest.raises(ImproperlyConfigured, match="GMAIL_QUERY_SCOPE is required"):
        module.raise_for_errors()


def test_demo_gmail_with_a_query_scope_loads() -> None:
    module = load_base(
        {
            **VALID_ENV,
            "GMAIL_TOKEN_JSON": '{"refresh_token": "r"}',
            "GMAIL_QUERY_SCOPE": "label:vantage-labs",
        }
    )

    module.raise_for_errors()
    assert module.GMAIL_QUERY_SCOPE == "label:vantage-labs"


def test_a_deployment_with_no_demo_sources_needs_no_pins() -> None:
    """A pin for a source that is not configured protects nothing, and
    demanding it would make a demo-less deployment carry settings that do not
    apply to it."""
    module = load_base(VALID_ENV)

    module.raise_for_errors()
    assert (module.DEMO_JIRA, module.DEMO_NOTION, module.DEMO_GMAIL) == (False, False, False)
