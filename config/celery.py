"""Celery application.

The queue split mirrors the Go implementation's River queues, and it is the
design rather than packaging: an agent run occupies its worker for tens of
seconds and a dozen paid LLM calls; a full source crawl makes hundreds of API
calls and can run for minutes; a write is one HTTP request whose latency a
person is watching. Sharing one queue would let a reindex stall the runs a user
is waiting on.
"""

import os

from celery import Celery

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings.dev")

app = Celery("cortex")
app.config_from_object("django.conf:settings", namespace="CELERY")
# Task modules come from CELERY_IMPORTS in settings rather than from
# autodiscovery. Autodiscovery imports `<app>.tasks` and registers whatever it
# finds there; `cortex.tasks.__init__` is deliberately Celery-free — it is the
# enqueue side, which the API imports and which must not pull Celery in — so
# there would be nothing there to find.
