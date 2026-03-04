"""ASGI entrypoint — this is what uvicorn serves.

ASGI is not a preference here. GET /api/runs/{id}/events holds a connection
open for the length of an agent run while polling Postgres; under WSGI that is
a blocked worker thread per viewer, and Django's dev server would buffer the
stream rather than deliver it.
"""

import os

from django.core.asgi import get_asgi_application

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings.dev")

application = get_asgi_application()
