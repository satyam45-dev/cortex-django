"""Building the configured provider.

A single seam, so nothing else in the codebase reads `OPENAI_API_KEY` or decides
what happens when it is missing. `identity-and-sources` replaces the body of
this function with per-user key decryption; every caller keeps working because
the signature does not change.
"""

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
