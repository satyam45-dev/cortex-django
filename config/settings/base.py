"""Base settings, loaded from the environment and validated at import time.

Ports `internal/config/config.go` from the Go implementation, including the
property that matters most about it: a missing-configuration failure names
**every** missing variable at once, not the first one found.

The Go version's comment explains why, and it applies identically here:
reporting one missing variable per restart turns first-run setup into a
guessing loop. Each helper below records its failure and returns a placeholder,
so loading continues and the exception raised at the bottom carries the
complete list.
"""

from __future__ import annotations

import os
import re
from datetime import timedelta
from pathlib import Path
from urllib.parse import unquote, urlparse

from django.core.exceptions import ImproperlyConfigured

from config.settings.dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent.parent

# Accumulated configuration failures. Appended to by the helpers, raised once at
# the end of this module.
_errors: list[str] = []


load_dotenv(BASE_DIR / ".env")


def env(name: str, *, default: str | None = None, required: bool = False) -> str:
    """Read a string variable. A required variable that is missing or empty is
    recorded as a failure rather than raised immediately."""
    raw = os.environ.get(name, "")
    value = raw.strip()
    if value:
        return value
    if default is not None:
        return default
    if required:
        _errors.append(f"{name} is required but not set")
    return ""


def env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        _errors.append(f"{name} must be an integer, got {raw!r}")
        return default


def env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    _errors.append(f"{name} must be a boolean, got {raw!r}")
    return default


def env_list(name: str, default: list[str] | None = None) -> list[str]:
    """Comma-separated, trimmed, empties dropped."""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return list(default or [])
    return [part.strip() for part in raw.split(",") if part.strip()]


_DURATION = re.compile(r"^(\d+)\s*(ms|s|m|h|d)$")
_DURATION_UNITS = {
    "ms": "milliseconds",
    "s": "seconds",
    "m": "minutes",
    "h": "hours",
    "d": "days",
}


def env_duration(name: str, default: timedelta) -> timedelta:
    """Accepts Go-style durations: "24h", "15m", "90s", "500ms", "7d"."""
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    match = _DURATION.match(raw)
    if not match:
        _errors.append(f"{name} must be a duration like '24h', '15m' or '90s', got {raw!r}")
        return default
    amount, unit = match.groups()
    return timedelta(**{_DURATION_UNITS[unit]: int(amount)})


def _database(url: str, name: str) -> dict[str, object]:
    """Parse a postgres:// URL into Django's DATABASES shape.

    Hand-rolled rather than adding `dj-database-url`: this is fifteen lines, the
    dependency set is deliberately small, and a dependency whose entire job is one
    `urlparse` call is not worth the supply-chain surface.
    """
    if not url:
        return {}
    parsed = urlparse(url)
    if parsed.scheme not in {"postgres", "postgresql"}:
        _errors.append(f"{name} must be a postgres:// URL, got scheme {parsed.scheme!r}")
        return {}
    options: dict[str, str] = {}
    # sslmode rides in the query string on hosted Postgres (Neon, Render).
    if "sslmode=" in (parsed.query or ""):
        for pair in parsed.query.split("&"):
            key, _, value = pair.partition("=")
            if key == "sslmode":
                options["sslmode"] = value
    return {
        "ENGINE": "django.db.backends.postgresql",
        "NAME": parsed.path.lstrip("/"),
        "USER": unquote(parsed.username or ""),
        "PASSWORD": unquote(parsed.password or ""),
        "HOST": parsed.hostname or "",
        "PORT": str(parsed.port or ""),
        "OPTIONS": options,
        "CONN_MAX_AGE": 60,
    }


# --------------------------------------------------------------------- core --

SECRET_KEY = env("DJANGO_SECRET_KEY", required=True)
DEBUG = False

# Closes DNS rebinding: Host is the one name a browser sends and script
# cannot forge, so an attacker.com record flipped to 127.0.0.1 still fails.
ALLOWED_HOSTS = env_list("DJANGO_ALLOWED_HOSTS", ["localhost", "127.0.0.1", "[::1]"])

INSTALLED_APPS = [
    "django.contrib.contenttypes",
    "django.contrib.sessions",
    "cortex",
]

# No CSRF token by design: one exact CORS origin plus a required JSON
# content type (which forces a preflight) carry it. Do not add it back.
MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "django.contrib.sessions.middleware.SessionMiddleware",
    "django.middleware.common.CommonMiddleware",
    "cortex.api.middleware.CorsMiddleware",
]

ROOT_URLCONF = "config.urls"
ASGI_APPLICATION = "config.asgi.application"
WSGI_APPLICATION = "config.wsgi.application"

TEMPLATES: list[dict[str, object]] = []

DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"
USE_TZ = True
TIME_ZONE = "UTC"
USE_I18N = False

# Must be >= the handler's own cap, or Django rejects first with its shape.
DATA_UPLOAD_MAX_MEMORY_SIZE = 64 * 1024

# ----------------------------------------------------------------- database --

DATABASES = {"default": _database(env("DATABASE_URL", required=True), "DATABASE_URL")}

# ------------------------------------------------------------------- queue --

CELERY_BROKER_URL = env("CELERY_BROKER_URL", default="redis://localhost:6379/0")
# Results to the database: nothing polls them, and on a metered Redis
# every result write is a billable command.
CELERY_RESULT_BACKEND = None
CELERY_TASK_ACKS_LATE = True
CELERY_TASK_REJECT_ON_WORKER_LOST = True
CELERY_WORKER_PREFETCH_MULTIPLIER = 1
CELERY_TASK_DEFAULT_QUEUE = "agent_runs"
CELERY_BROKER_CONNECTION_RETRY_ON_STARTUP = True

# Explicit, not autodiscovered: cortex.tasks.__init__ is deliberately
# Celery-free, so autodiscovery would import it and find no tasks.
CELERY_IMPORTS = (
    "cortex.tasks.runs",
    "cortex.tasks.index",
    "cortex.tasks.writes",
    "cortex.tasks.expire",
)

# In-process with the worker (-B) rather than a second service: the host
# charges per service and a once-a-minute sweep does not justify one.
CELERY_BEAT_SCHEDULE = {
    "reap-pending-runs": {
        "task": "cortex.reap_pending_runs",
        "schedule": 60.0,
        "options": {"queue": "agent_runs"},
    },
    # Hourly, against a limit measured in hours: the sweep exists to unstick
    # runs nobody answered, not to make a stale proposal unexecutable — the
    # approve query already refuses one in the same predicate as the status.
    "expire-actions": {
        "task": "cortex.expire_actions",
        "schedule": 3600.0,
        "options": {"queue": "write_actions"},
    },
}

# How long a run may sit pending before the sweep fails it. Needed because
# the enqueue is a second write: a crash between the two strands the run.
PENDING_RUN_TIMEOUT = env_duration("PENDING_RUN_TIMEOUT", timedelta(minutes=5))

# How long an approved write may sit unexecuted before the sweep re-queues it.
# Needed for the same reason: the execution enqueue is a second write, and a
# crash between the two leaves an approval nothing will ever carry out.
APPROVED_REENQUEUE_AFTER = env_duration("APPROVED_REENQUEUE_AFTER", timedelta(minutes=5))

# --------------------------------------------------------------------- llm --

OPENAI_API_KEY = env("OPENAI_API_KEY")
OPENAI_BASE_URL = env("OPENAI_BASE_URL")
LLM_MODEL = env("LLM_MODEL", default="gpt-4o")
LLM_UTILITY_MODEL = env("LLM_UTILITY_MODEL", default="gpt-4o-mini")
EMBEDDING_MODEL = env("EMBEDDING_MODEL", default="text-embedding-3-small")
MAX_ITERATIONS = env_int("MAX_ITERATIONS", 12)
CONTEXT_TOKEN_BUDGET = env_int("CONTEXT_TOKEN_BUDGET", 80000)

# -------------------------------------------------------------------- auth --

# Exactly one origin. No wildcard, no list, no regex — this grant is half of the
# CSRF defence, and it only works because it is exact.
FRONTEND_ORIGIN = env("FRONTEND_ORIGIN", default="http://localhost:3000")

# This server's own public origin. The two Google redirect URIs are built from
# it, and they must match what is registered on the OAuth client exactly.
PORT = env("PORT", default="8000")
API_PUBLIC_URL = env("API_PUBLIC_URL").rstrip("/")

GOOGLE_OAUTH_CLIENT_ID = env("GOOGLE_OAUTH_CLIENT_ID")
GOOGLE_OAUTH_CLIENT_SECRET = env("GOOGLE_OAUTH_CLIENT_SECRET")
AUTH_ALLOWED_EMAILS = [e.lower() for e in env_list("AUTH_ALLOWED_EMAILS")]
ADMIN_EMAILS = [e.lower() for e in env_list("ADMIN_EMAILS")]
AUTH_API_TOKEN = env("AUTH_API_TOKEN")
DEV_USER_EMAIL = env("DEV_USER_EMAIL", default="dev@cortex.local")

SESSION_ENGINE = "django.contrib.sessions.backends.db"
SESSION_COOKIE_HTTPONLY = True
SESSION_COOKIE_SECURE = env_bool("SESSION_COOKIE_SECURE", False)
# Lax is never sent cross-site, so the session simply never arrives and
# every call 401s. None requires Secure, so the two move together.
SESSION_COOKIE_CROSS_SITE = env_bool("SESSION_COOKIE_CROSS_SITE", False)
SESSION_COOKIE_SAMESITE = "None" if SESSION_COOKIE_CROSS_SITE else "Lax"
SESSION_COOKIE_AGE = 30 * 24 * 60 * 60

# ------------------------------------------------------------------ limits --

RUNS_PER_USER_PER_HOUR = env_int("RUNS_PER_USER_PER_HOUR", 20)
WRITES_PER_USER_PER_HOUR = env_int("WRITES_PER_USER_PER_HOUR", 10)
ACTION_TTL = env_duration("ACTION_TTL", timedelta(hours=24))
INDEX_REFRESH_COOLDOWN = env_duration("INDEX_REFRESH_COOLDOWN", timedelta(minutes=15))
# Caps one crawl. Without it a crawl is unbounded in both time and OpenAI spend.
INDEX_MAX_DOCUMENTS = env_int("INDEX_MAX_DOCUMENTS", 400)

# ----------------------------------------------------------------- sources --

JIRA_BASE_URL = env("JIRA_BASE_URL")
JIRA_EMAIL = env("JIRA_EMAIL")
JIRA_API_TOKEN = env("JIRA_API_TOKEN")
JIRA_PROJECTS = env_list("JIRA_PROJECTS")
NOTION_TOKEN = env("NOTION_TOKEN")
NOTION_PARENT_PAGE_ID = env("NOTION_PARENT_PAGE_ID")
GMAIL_CREDENTIALS_JSON = env("GMAIL_CREDENTIALS_JSON")
GMAIL_TOKEN_PATH = env("GMAIL_TOKEN_PATH")
# The cached token as raw JSON, for a host with no persistent filesystem.
GMAIL_TOKEN_JSON = env("GMAIL_TOKEN_JSON")
GMAIL_QUERY_SCOPE = env("GMAIL_QUERY_SCOPE")
GMAIL_SEND_ALLOWED_DOMAINS = env_list("GMAIL_SEND_ALLOWED_DOMAINS")

# Which demo sources are actually configured. A pin is demanded per source: one
# for a source that is not configured protects nothing.
DEMO_JIRA = bool(JIRA_BASE_URL and JIRA_EMAIL and JIRA_API_TOKEN)
DEMO_NOTION = bool(NOTION_TOKEN)
DEMO_GMAIL = bool(GMAIL_TOKEN_JSON or (GMAIL_TOKEN_PATH and Path(GMAIL_TOKEN_PATH).exists()))

# Half a Jira credential authenticates nothing, and the failure would surface as
# a 401 on the first tool call rather than at boot.
_JIRA_FIELDS = {
    "JIRA_BASE_URL": JIRA_BASE_URL,
    "JIRA_EMAIL": JIRA_EMAIL,
    "JIRA_API_TOKEN": JIRA_API_TOKEN,
}
if any(_JIRA_FIELDS.values()) and not all(_JIRA_FIELDS.values()):
    _absent = ", ".join(name for name, value in _JIRA_FIELDS.items() if not value)
    _errors.append(f"demo Jira is partly configured: {_absent} must be set too")

# The demo Gmail account is a real mailbox and the demo Jira site has real
# projects, so an empty pin is a safety hole rather than a wider default.
if DEMO_GMAIL and not GMAIL_QUERY_SCOPE:
    _errors.append(
        "GMAIL_QUERY_SCOPE is required with demo Gmail: it pins every demo "
        "search to one slice of a real mailbox"
    )
if DEMO_JIRA and not JIRA_PROJECTS:
    _errors.append("JIRA_PROJECTS is required with demo Jira: it pins the agent to those projects")

# ---------------------------------------------------------------- crypto ----


def _encryption_key(raw: str) -> bytes:
    """Decode and validate the AES-256-GCM key. Accepts hex **or** base64.

    The decode itself lives in `cortex.keys.cipher.decode_secret`, which is the
    one implementation the cipher also uses — both encodings are supported
    deliberately, and it is not tolerance for its own sake. The Go
    implementation takes 64 hex characters, and the two backends are meant to be
    interchangeable against one database: the key encrypts
    `user_llm_keys.key_ciphertext` and
    `user_connections.credentials_ciphertext`, so if Django derived different
    bytes from the same configured string, every credential written by the Go
    backend would fail to decrypt — and it would fail as an authentication tag
    mismatch, which reads like data corruption rather than like a config
    mismatch.

    Validated at import rather than at first use, because a wrong-length key
    fails every encrypt and decrypt — discovering that when somebody first
    pastes an API key, rather than at boot, turns a configuration mistake into a
    runtime one.
    """
    if not raw:
        return b""
    # Imported here, not at module scope: this module executes before the app
    # registry does, and the target is deliberately free of Django imports.
    from cortex.keys.cipher import decode_secret

    try:
        return decode_secret(raw)
    except ValueError as exc:
        _errors.append(f"LLM_KEY_ENCRYPTION_SECRET {exc}")
        return b""


LLM_KEY_ENCRYPTION_SECRET = _encryption_key(env("LLM_KEY_ENCRYPTION_SECRET"))

# --------------------------------------------------------------- logging ----

LOGGING = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {"simple": {"format": "%(levelname)s %(name)s %(message)s"}},
    "handlers": {"console": {"class": "logging.StreamHandler", "formatter": "simple"}},
    "root": {"handlers": ["console"], "level": env("LOG_LEVEL", default="INFO")},
}


def raise_for_errors() -> None:
    """Raise a single exception naming every configuration failure."""
    if _errors:
        joined = "\n  - ".join(_errors)
        raise ImproperlyConfigured(f"invalid configuration:\n  - {joined}")
