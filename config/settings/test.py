"""Test settings.

Celery runs eagerly: enqueues go through a FakeEnqueuer and tasks are called
directly, so no broker is needed and the suite passes on a fresh clone. The .env
load happens first because TEST_DATABASE_URL must be in the environment by the
time DATABASE_URL is defaulted from it.
"""

import os
from pathlib import Path

from config.settings.dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent.parent / ".env")

os.environ.setdefault("DJANGO_SECRET_KEY", "test-only-not-a-real-secret")
# Never the dev database. The empty fallback makes a missing
# TEST_DATABASE_URL fail loudly instead of silently inheriting it.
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
