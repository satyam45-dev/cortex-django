"""Root URL configuration.

/healthz is mounted at the project root rather than under /api: it is the
platform's liveness probe, and a health check that depends on the API's auth
and CORS stack is checking the wrong thing.
"""

from django.urls import path

from cortex.api.health import healthz
from cortex.api.router import api

# Importing the handler modules is what registers them on the API instance;
# each one decorates its view with `@api.<method>` at import time. Listed here
# rather than inside router.py so the router does not import its own callers.
from cortex.api import chat, runs  # noqa: F401  isort:skip

urlpatterns = [
    path("healthz", healthz, name="healthz"),
    path("api/", api.urls),
]

# Django renders its own HTML page for an unresolved URL, which the frontend's
# API client cannot read — it parses body.error and would get a JSON decode
# failure instead. These keep the one error shape across the whole surface.
handler404 = "cortex.api.fallback.not_found"
handler500 = "cortex.api.fallback.server_error"
