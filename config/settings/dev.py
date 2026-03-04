"""Local development settings."""

from .base import *  # noqa: F403
from .base import env_bool, raise_for_errors

DEBUG = env_bool("DJANGO_DEBUG", True)

raise_for_errors()
