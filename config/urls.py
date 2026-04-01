"""Root URL configuration.

/healthz is mounted at the project root rather than under /api: it is the
platform's liveness probe, and a health check that depends on the API's auth
and CORS stack is checking the wrong thing.
"""

from django.urls import path

from cortex.api.health import healthz
from cortex.api.router import api

# Importing these registers their routes; listed here so the router does
# not import its own callers.
from cortex.api import (  # noqa: F401  isort:skip
    actions,
    admin,
    authviews,
    chat,
    connection_writes,
    connections,
    connections_gmail,
    conversations,
    documents,
    events,
    runs,
    settings,
    trace,
)

urlpatterns = [
    path("healthz", healthz, name="healthz"),
    path("api/", api.urls),
]

# Django's HTML 404 page is unreadable to a client that parses body.error.
handler404 = "cortex.api.fallback.not_found"
handler500 = "cortex.api.fallback.server_error"
