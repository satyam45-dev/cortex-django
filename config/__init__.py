"""Django project package.

Importing the Celery app here is what makes @shared_task bind to it when
Django starts, whether the process is a web server or a worker.
"""

from config.celery import app as celery_app

__all__ = ("celery_app",)
