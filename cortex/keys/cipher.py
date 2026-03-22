"""The AES-256-GCM envelope every stored credential sits inside.

Ports `internal/keys/cipher.go`. One secret, a fresh nonce per call, and no
other module in the codebase touching a cipher primitive.

Deliberately free of Django imports: `config/settings/base.py` calls
`decode_secret` while the settings module is still executing, which is long
before the app registry exists.
"""

from __future__ import annotations

import base64
import os
import re

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

# AES-GCM's standard nonce length. Prepended to every blob this produces.
NONCE_BYTES = 12

_HEX64 = re.compile(r"^[0-9a-fA-F]{64}$")

HEX_OR_BASE64 = "must be 64 hex characters or base64 decoding to 32 bytes"


class UnusableCredentials(Exception):
    """A stored blob that cannot be opened.

    Either it was sealed under a different secret (rotation) or it is corrupt,
    and the distinction does not matter to the caller: the credential is
    unusable and must be re-added. It never heals on retry, which is what
    separates it from a transient database failure.
    """


def decode_secret(raw: str) -> bytes:
    """Decode the configured encryption secret. Accepts hex **or** base64.

    Both encodings on purpose, and not tolerance for its own sake: the Go
    backend takes 64 hex characters, this repo's `.env.example` documents
    base64, and the two backends are meant to be interchangeable against one
    database. Deriving different bytes from the same configured string would
    make every credential written by one undecryptable by the other — and it
    would fail as an authentication tag mismatch, which reads like data
    corruption rather than a configuration mismatch.
    """
    if _HEX64.match(raw):
        return bytes.fromhex(raw)
    try:
        key = base64.b64decode(raw, validate=True)
    except Exception as exc:
        raise ValueError(HEX_OR_BASE64) from exc
    if len(key) != 32:
        raise ValueError(f"must decode to exactly 32 bytes, got {len(key)}")
    return key


class Cipher:
    """Seals and opens credential material under one AES-256-GCM key."""

    def __init__(self, secret: bytes | str) -> None:
        """`secret` is the decoded 32-byte key, or the configured string itself.

        Either way the decode is `decode_secret`'s, so a key pasted straight
        into a test and one validated at settings import cannot disagree.
        """
        raw = decode_secret(secret) if isinstance(secret, str) else bytes(secret)
        if len(raw) != 32:
            raise ValueError(f"keys: encryption secret is {len(raw)} bytes, want 32")
        self._aead = AESGCM(raw)

    def encrypt(self, plaintext: str) -> bytes:
        """Seal plaintext as nonce ‖ ciphertext‖tag.

        A fresh random nonce per call is what makes storing many credentials
        under one secret safe; reusing one under AES-GCM leaks both plaintexts.
        """
        nonce = os.urandom(NONCE_BYTES)
        return nonce + self._aead.encrypt(nonce, plaintext.encode(), None)

    def decrypt(self, blob: bytes) -> str:
        """Open a blob produced by `encrypt`, or raise `UnusableCredentials`."""
        raw = bytes(blob)
        if len(raw) < NONCE_BYTES:
            raise UnusableCredentials("keys: ciphertext shorter than a nonce")
        try:
            return self._aead.decrypt(raw[:NONCE_BYTES], raw[NONCE_BYTES:], None).decode()
        except (InvalidTag, UnicodeDecodeError) as exc:
            raise UnusableCredentials("keys: stored credential could not be decrypted") from exc


def build_cipher() -> Cipher:
    """The process-wide cipher, built from the already-validated setting."""
    from django.conf import settings

    return Cipher(bytes(settings.LLM_KEY_ENCRYPTION_SECRET))
