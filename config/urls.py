"""Root URL configuration.

/healthz is mounted at the project root rather than under /api: it is the
platform's liveness probe, and a health check that depends on the API's auth
and CORS stack is checking the wrong thing.
"""

from django.urls import path

from cortex.api.health import healthz
from cortex.api.router import api

urlpatterns = [
    path("healthz", healthz, name="healthz"),
    path("api/", api.urls),
]
