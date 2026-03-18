"""A fake Google: an RSA signing key, a JWK set, and minted ID tokens.

No test in this suite ever reaches accounts.google.com. The signing key is
generated once per session and the endpoints are served by respx, which is what
lets the callback's signature, issuer, audience, expiry and nonce checks each be
exercised by changing one claim at a time.
"""

from __future__ import annotations

import base64
import json
import time
from typing import Any

from cryptography.hazmat.primitives.asymmetric import padding, rsa
from cryptography.hazmat.primitives.hashes import SHA256

# Reserved TLDs, so a misconfigured test cannot reach the real endpoints.
AUTH_URL = "https://accounts.google.test/o/oauth2/v2/auth"
TOKEN_URL = "https://oauth2.googleapis.test/token"
JWKS_URL = "https://www.googleapis.test/oauth2/v3/certs"
ISSUER = "https://accounts.google.test"

CLIENT_ID = "cortex-test-client.apps.googleusercontent.com"
CLIENT_SECRET = "cortex-test-secret"

KID = "test-key-1"
OTHER_KID = "test-key-2"

# 2048 bits is the smallest size `cryptography` will sign RS256 with, and the
# pair is generated once because generation dominates the runtime of every test
# that needs one.
SIGNING_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
# A second, never-published key, for the "signed by an unknown key" case.
FOREIGN_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)


def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def _int_b64(value: int) -> str:
    return _b64(value.to_bytes((value.bit_length() + 7) // 8, "big"))


def jwks(key: rsa.RSAPrivateKey | None = None, kid: str = KID) -> dict[str, Any]:
    """The published key set."""
    numbers = (key or SIGNING_KEY).public_key().public_numbers()
    return {
        "keys": [
            {
                "kty": "RSA",
                "use": "sig",
                "alg": "RS256",
                "kid": kid,
                "n": _int_b64(numbers.n),
                "e": _int_b64(numbers.e),
            }
        ]
    }


def id_token(
    *,
    nonce: str,
    sub: str = "google-sub-1",
    email: str = "person@example.com",
    name: str = "A Person",
    picture: str = "https://example.test/avatar.png",
    email_verified: bool = True,
    aud: str = CLIENT_ID,
    iss: str = ISSUER,
    exp: float | None = None,
    kid: str = KID,
    alg: str = "RS256",
    key: rsa.RSAPrivateKey | None = None,
) -> str:
    """Mint a signed ID token. Every argument is a knob a rejection test turns."""
    header = {"alg": alg, "kid": kid, "typ": "JWT"}
    payload: dict[str, Any] = {
        "iss": iss,
        "aud": aud,
        "exp": int(exp if exp is not None else time.time() + 600),
        "iat": int(time.time()),
        "sub": sub,
        "email": email,
        "email_verified": email_verified,
        "name": name,
        "picture": picture,
        "nonce": nonce,
    }
    signing_input = f"{_b64(_json(header))}.{_b64(_json(payload))}"
    signature = (key or SIGNING_KEY).sign(signing_input.encode(), padding.PKCS1v15(), SHA256())
    return f"{signing_input}.{_b64(signature)}"


def unsigned_id_token(**claims: Any) -> str:
    """A token whose header says `alg: none` and which carries no signature —
    the classic algorithm-confusion attempt."""
    header = _b64(_json({"alg": "none", "kid": KID, "typ": "JWT"}))
    body = _b64(_json({"iss": ISSUER, "aud": CLIENT_ID, **claims}))
    return f"{header}.{body}."


def token_response(id_token_value: str, **extra: Any) -> dict[str, Any]:
    return {
        "access_token": "fake-access-token",
        "token_type": "Bearer",
        "expires_in": 3600,
        "id_token": id_token_value,
        **extra,
    }


def _json(value: dict[str, Any]) -> bytes:
    return json.dumps(value, separators=(",", ":")).encode()
