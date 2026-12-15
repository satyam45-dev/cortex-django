"""Root URL configuration."""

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
    connections_oauth,
    conversations,
    documents,
    passwordviews,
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
