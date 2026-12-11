"""One run's completion provider, built from its owner's stored key."""

from __future__ import annotations

from uuid import UUID

from django.conf import settings

from cortex.agent.orchestrator import LLMKeyUnavailable
from cortex.keys.service import NoKeyError, UnusableKeyError, build_key_service
from cortex.llm import OpenAIProvider, Provider


def provider_for_user(user_id: UUID) -> Provider:
    """Build the provider a run bills to."""
    try:
        provider, api_key = build_key_service().get(user_id)
    except (NoKeyError, UnusableKeyError) as exc:
        raise LLMKeyUnavailable(str(exc)) from exc

    if provider != "openai":
        raise LLMKeyUnavailable(f"keys: provider {provider!r} is not implemented")

    return OpenAIProvider(
        api_key=api_key,
        base_url=str(settings.OPENAI_BASE_URL),
        default_model=str(settings.LLM_MODEL),
        embedding_model=str(settings.EMBEDDING_MODEL),
    )
