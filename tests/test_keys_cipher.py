"""The AES-256-GCM envelope that seals every stored credential."""

from __future__ import annotations

import base64

import pytest

from cortex.keys import NONCE_BYTES, Cipher, UnusableCredentials, decode_secret

SECRET = base64.b64encode(bytes(range(32))).decode()
OTHER_SECRET = base64.b64encode(bytes(range(32, 64))).decode()


def test_encrypt_decrypt_round_trips() -> None:
    cipher = Cipher(SECRET)
    assert cipher.decrypt(cipher.encrypt("sk-secret-value")) == "sk-secret-value"


def test_two_encryptions_of_the_same_plaintext_differ() -> None:
    """A fresh nonce per call is what makes one secret safe for many keys."""
    cipher = Cipher(SECRET)
    assert cipher.encrypt("same") != cipher.encrypt("same")


def test_the_plaintext_is_not_a_substring_of_the_ciphertext() -> None:
    cipher = Cipher(SECRET)
    assert b"sk-plaintext" not in cipher.encrypt("sk-plaintext")


def test_a_blob_shorter_than_a_nonce_raises() -> None:
    cipher = Cipher(SECRET)
    with pytest.raises(UnusableCredentials):
        cipher.decrypt(b"x" * (NONCE_BYTES - 1))


def test_a_blob_from_another_secret_raises() -> None:
    blob = Cipher(SECRET).encrypt("sk-secret-value")
    with pytest.raises(UnusableCredentials):
        Cipher(OTHER_SECRET).decrypt(blob)


def test_a_corrupted_blob_raises() -> None:
    cipher = Cipher(SECRET)
    blob = bytearray(cipher.encrypt("sk-secret-value"))
    blob[-1] ^= 0xFF
    with pytest.raises(UnusableCredentials):
        cipher.decrypt(bytes(blob))


@pytest.mark.parametrize("secret", ["", "not-base64!!", base64.b64encode(b"short").decode(), "ab"])
def test_a_secret_that_does_not_decode_to_thirty_two_bytes_is_rejected(secret: str) -> None:
    with pytest.raises(ValueError):
        Cipher(secret)


def test_hex_and_base64_secrets_decode_to_the_same_bytes() -> None:
    """The Go backend configures hex, this one base64; one database serves both."""
    raw = bytes(range(32))
    assert decode_secret(raw.hex()) == raw
    assert decode_secret(base64.b64encode(raw).decode()) == raw


def test_a_go_written_blob_opens_under_the_base64_spelling_of_the_same_key() -> None:
    raw = bytes(range(32))
    blob = Cipher(raw.hex()).encrypt("written-by-go")
    assert Cipher(base64.b64encode(raw).decode()).decrypt(blob) == "written-by-go"
