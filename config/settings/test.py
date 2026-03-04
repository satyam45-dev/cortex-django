"""Test settings.

Celery runs eagerly: every test that exercises an enqueue does so through a
FakeEnqueuer, and the few that exercise a task call the task function directly.
Neither needs a broker, and a test suite that silently requires one is a test
suite that fails on a fresh clone.

The .env load happens here, before anything else, because the defaults below
are derived from it — TEST_DATABASE_URL has to exist in the environment by the
time DATABASE_URL is defaulted from it.
"""

import os
from pathlib import Path

from config.settings.dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent.parent / ".env")

os.environ.setdefault("DJANGO_SECRET_KEY", "test-only-not-a-real-secret")
# The suite must never be able to reach the development database. Pointing
# DATABASE_URL at TEST_DATABASE_URL is what guarantees that, and the empty
# fallback makes a missing TEST_DATABASE_URL fail loudly in the config loader
# rather than silently inheriting the dev database from .env.
os.environ["DATABASE_URL"] = os.environ.get("TEST_DATABASE_URL", "")
# 32 zero bytes, base64 — a real length so the validator is exercised, an
# obviously fake value so it can never be mistaken for a live key.
os.environ["LLM_KEY_ENCRYPTION_SECRET"] = "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA="

from .base import *  # noqa: E402, F403
from .base import raise_for_errors  # noqa: E402

DEBUG = False

CELERY_TASK_ALWAYS_EAGER = True
CELERY_TASK_EAGER_PROPAGATES = True

raise_for_errors()
