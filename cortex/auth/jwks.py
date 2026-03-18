"""Google's published signing keys, fetched and cached.

Ports `internal/auth/jwks.go`.
"""

from __future__ import annotations

import base64
import json
import threading
import time
from typing import Any

import httpx
from cryptography.hazmat.primitives.asymmetric.rsa import RSAPublicKey, RSAPublicNumbers

# Google rotates on the order of days; an hour keeps the stale window small
# without hammering the endpoint.
JWKS_TTL = 3600.0
# Bounds how often an unknown kid can force a refetch. Without it a stream of
# forged tokens with made-up kids turns every failed login into a call to Google.
JWKS_REFETCH_COOLDOWN = 60.0
JWKS_TIMEOUT = 10.0
# A key set is a few kilobytes; anything larger is not one.
JWKS_MAX_BYTES = 1 << 20


class JWKSError(Exception):
    """The key set could not be fetched, parsed, or did not hold the key."""


class JWKSCache:
    """Caches an RSA JWK set, refetching on expiry and on an unknown kid.

    Lock-guarded because several logins can land at once and each would
    otherwise notice the staleness and fire its own fetch.
    """

    def __init__(
        self, url: str, *, http_client: httpx.Client | None = None, ttl: float = JWKS_TTL
    ) -> None:
        self._url = url
        self._http = http_client
        self._ttl = ttl
        self._lock = threading.Lock()
        self._keys: dict[str, RSAPublicKey] = {}
        self._fetched = 0.0

    def key(self, kid: str) -> RSAPublicKey:
        """The public key with this kid, fetching or refetching as needed."""
        with self._lock:
            age = time.monotonic() - self._fetched if self._fetched else float("inf")
            stale = age >= self._ttl
            key = self._keys.get(kid)
            if key is not None and not stale:
                return key
            # Unknown kid or stale set: refetch, but never more often than the
            # cooldown — a fresh fetch that still lacks the kid means the token
            # is forged or ancient, not that Google rotated twice in a minute.
            if stale or age >= JWKS_REFETCH_COOLDOWN:
                self._fetch()
            key = self._keys.get(kid)
            if key is None:
                raise JWKSError(f"auth: no JWKS key with kid {kid!r}")
            return key

    def _fetch(self) -> None:
        client = self._http or httpx.Client(timeout=JWKS_TIMEOUT)
        try:
            response = client.get(self._url)
        except httpx.HTTPError as exc:
            raise JWKSError(f"auth: fetch JWKS: {exc}") from exc
        finally:
            if self._http is None:
                client.close()
        if response.status_code != 200:
            raise JWKSError(f"auth: JWKS endpoint returned HTTP {response.status_code}")

        keys = parse_jwks(response.content[:JWKS_MAX_BYTES])
        if not keys:
            raise JWKSError(f"auth: JWKS at {self._url} held no usable RSA keys")
        self._keys = keys
        self._fetched = time.monotonic()


def parse_jwks(raw: bytes) -> dict[str, RSAPublicKey]:
    """Decode a JWK set into RSA public keys by kid, skipping what it cannot use."""
    try:
        body = json.loads(raw or b"{}")
    except ValueError as exc:
        raise JWKSError(f"auth: parse JWKS: {exc}") from exc
    if not isinstance(body, dict):
        raise JWKSError("auth: parse JWKS: not a JSON object")

    keys: dict[str, RSAPublicKey] = {}
    entries = body.get("keys")
    for entry in entries if isinstance(entries, list) else []:
        if not isinstance(entry, dict):
            continue
        kid = entry.get("kid")
        if entry.get("kty") != "RSA" or not isinstance(kid, str) or not kid:
            continue
        try:
            modulus = _big_int(entry["n"])
            exponent = _big_int(entry["e"])
        except (KeyError, TypeError, ValueError):
            continue
        keys[kid] = RSAPublicNumbers(e=exponent, n=modulus).public_key()
    return keys


def _big_int(value: Any) -> int:
    """Decode a base64url JWK parameter into the integer it encodes."""
    if not isinstance(value, str):
        raise TypeError("JWK parameter is not a string")
    padded = value + "=" * (-len(value) % 4)
    return int.from_bytes(base64.urlsafe_b64decode(padded), "big")
