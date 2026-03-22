"""The one path to `user_llm_keys`.

Ports `internal/keys/service.go`. Everything above this handles either
ciphertext or short-lived plaintext; nothing else in the codebase touches the
cipher.
"""

from __future__ import annotations

from uuid import UUID

from cortex.keys.cipher import Cipher, UnusableCredentials, build_cipher
from cortex.models import UserLLMKey


class NoKeyError(Exception):
    """The user has no stored LLM key."""


class UnusableKeyError(Exception):
    """A stored key exists but cannot be decrypted.

    Like `NoKeyError` it does not heal on retry — the user must re-add their key
    — which is what separates both from a transient database failure.
    """


class KeyService:
    """Reads and writes users' encrypted LLM keys."""

    def __init__(self, cipher: Cipher) -> None:
        self._cipher = cipher

    def save(self, user_id: UUID, provider: str, api_key: str) -> str:
        """Encrypt and store a key, returning the last4 for display. The caller
        has already validated it live against the provider."""
        last4 = api_key[-4:]
        UserLLMKey.objects.update_or_create(
            user_id=user_id,
            defaults={
                "provider": provider,
                "key_ciphertext": self._cipher.encrypt(api_key),
                "key_last4": last4,
            },
        )
        return last4

    def get(self, user_id: UUID) -> tuple[str, str]:
        """Decrypt a stored key. The plaintext exists only in the caller's memory
        for one request or run: decrypt → use → discard."""
        row = UserLLMKey.objects.filter(user_id=user_id).first()
        if row is None:
            raise NoKeyError("keys: no llm key on file")
        try:
            return row.provider, self._cipher.decrypt(bytes(row.key_ciphertext))
        except UnusableCredentials as exc:
            raise UnusableKeyError("keys: stored llm key is unusable") from exc

    def info(self, user_id: UUID) -> tuple[str, str]:
        """What the API may show: provider and last4, never the key."""
        row = (
            UserLLMKey.objects.filter(user_id=user_id).values_list("provider", "key_last4").first()
        )
        if row is None:
            raise NoKeyError("keys: no llm key on file")
        return row[0], row[1]

    def delete(self, user_id: UUID) -> None:
        deleted, _ = UserLLMKey.objects.filter(user_id=user_id).delete()
        if not deleted:
            raise NoKeyError("keys: no llm key on file")


def build_key_service() -> KeyService:
    return KeyService(build_cipher())
