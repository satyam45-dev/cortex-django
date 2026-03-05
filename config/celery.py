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
# From CELERY_IMPORTS, not autodiscovery: cortex.tasks.__init__ is the
# enqueue side and stays Celery-free, so there is nothing there to find.
