"""WSGI entrypoint, kept for management tooling that expects one.

Not used to serve this application: see config/asgi.py.
"""

import os

from django.core.wsgi import get_wsgi_application

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings.dev")

application = get_wsgi_application()
