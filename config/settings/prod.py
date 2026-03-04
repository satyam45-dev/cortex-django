"""Deployed settings.

Two invariants are enforced here rather than documented, because both are
silent when wrong: DEBUG leaks stack traces and settings into HTTP responses,
and a non-Secure session cookie is refused outright by browsers when
SameSite=None — which presents as "login is broken" rather than as a cookie
policy.
"""

from django.core.exceptions import ImproperlyConfigured

from .base import *  # noqa: F403
from .base import SESSION_COOKIE_CROSS_SITE, env_bool, raise_for_errors

DEBUG = False

if env_bool("DJANGO_DEBUG", False):
    raise ImproperlyConfigured("DJANGO_DEBUG must not be true in production")

SESSION_COOKIE_SECURE = env_bool("SESSION_COOKIE_SECURE", True)
if not SESSION_COOKIE_SECURE:
    raise ImproperlyConfigured("SESSION_COOKIE_SECURE must be true in production")
if SESSION_COOKIE_CROSS_SITE and not SESSION_COOKIE_SECURE:
    raise ImproperlyConfigured("SESSION_COOKIE_CROSS_SITE requires SESSION_COOKIE_SECURE")

SECURE_PROXY_SSL_HEADER = ("HTTP_X_FORWARDED_PROTO", "https")

raise_for_errors()
