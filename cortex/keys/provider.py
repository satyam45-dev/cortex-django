"""One run's completion provider, built from its owner's stored key.

Ports `Config.ProviderForUser` in the Go `app` wiring. It lives beside the key
service rather than in `cortex.llm` because it is the one caller allowed to hold
a decrypted key: decrypt → construct → discard, and the plaintext never leaves
this function's frame.
"""

from __future__ import annotations

from uuid import UUID

from django.conf import settings

from cortex.agent.orchestrator import LLMKeyUnavailable
from cortex.keys.service import NoKeyError, UnusableKeyError, build_key_service
from cortex.llm import OpenAIProvider, Provider


def provider_for_user(user_id: UUID) -> Provider:
    """Build the provider a run bills to.

    Only conditions that cannot heal on retry raise `LLMKeyUnavailable`, which
    is what fails the run permanently; a transient database failure passes
    through as itself so the task retries.
    """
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
