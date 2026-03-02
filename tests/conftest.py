"""Shared pytest fixtures."""

from __future__ import annotations

import pytest


@pytest.fixture
def dev_user_email() -> str:
    from django.conf import settings

    return str(settings.DEV_USER_EMAIL)
