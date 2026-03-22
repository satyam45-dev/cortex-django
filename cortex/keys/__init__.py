"""Storage of users' LLM API keys: AES-256-GCM at rest, decrypted per request,
plaintext never logged and never returned by any endpoint.

Only the cipher is re-exported here. `cortex.keys.service` imports the ORM, and
this package is reachable from `config/settings/base.py` — which runs before the
app registry exists — so a model import at this level would break settings load.
"""

from cortex.keys.cipher import NONCE_BYTES, Cipher, UnusableCredentials, build_cipher, decode_secret

__all__ = [
    "NONCE_BYTES",
    "Cipher",
    "UnusableCredentials",
    "build_cipher",
    "decode_secret",
]
