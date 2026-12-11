"""Building the configured provider."""

from __future__ import annotations

from django.conf import settings

from cortex.llm.openai_provider import OpenAIProvider
from cortex.llm.provider import Provider


def build_provider() -> Provider:
    """Build the process-wide provider from settings."""
    return OpenAIProvider(
        api_key=settings.OPENAI_API_KEY,
        base_url=settings.OPENAI_BASE_URL,
        default_model=settings.LLM_MODEL,
        embedding_model=settings.EMBEDDING_MODEL,
    )
