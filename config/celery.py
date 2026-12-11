"""Celery application."""

import os

from celery import Celery

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings.dev")

app = Celery("cortex")
app.config_from_object("django.conf:settings", namespace="CELERY")
# From CELERY_IMPORTS, not autodiscovery: cortex.tasks.__init__ is the
# enqueue side and stays Celery-free, so there is nothing there to find.
