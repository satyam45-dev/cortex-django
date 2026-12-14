"""Password hashing in the Go backend's format, so one stored hash works on both."""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import os
import unicodedata

ITERATIONS = 600_000  # OWASP's 2023 figure for PBKDF2-SHA256
KEY_LEN = 32
SCHEME = "pbkdf2-sha256"
MIN_LEN = 8
# Bounds the work one request can ask the hash to do (bytes, as Go counts).
MAX_LEN = 256


def password_problem(pw: str) -> str:
    """What a new password is missing, or "" if acceptable. Sign-in does not
    check this: it accepts whatever was set before."""
    upper = lower = digit = symbol = False
    for ch in pw:
        if ch.isupper():
            upper = True
        elif ch.islower():
            lower = True
        elif unicodedata.category(ch) == "Nd":
            digit = True
        elif not ch.isspace() and not ch.isalpha():
            symbol = True
    if len(pw) < MIN_LEN:
        return "use at least 8 characters"
    if len(pw.encode()) > MAX_LEN:
        return "use at most 256 characters"
    if not pw.strip():
        return "a password can't be only spaces"
    if not upper:
        return "add an uppercase letter"
    if not lower:
        return "add a lowercase letter"
    if not digit:
        return "add a number"
    if not symbol:
        return "add a symbol, like ! or #"
    return ""


def _b64(raw: bytes) -> str:
    return base64.b64encode(raw).decode().rstrip("=")


def _unb64(text: str) -> bytes:
    return base64.b64decode(text + "=" * (-len(text) % 4), validate=True)


def hash_password(password: str) -> str:
    salt = os.urandom(16)
    key = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, ITERATIONS, KEY_LEN)
    return f"{SCHEME}${ITERATIONS}${_b64(salt)}${_b64(key)}"


def check_password(stored: str, password: str) -> bool:
    """A malformed stored value never matches."""
    parts = stored.split("$")
    if len(parts) != 4 or parts[0] != SCHEME or not parts[1].isdigit() or int(parts[1]) < 1:
        return False
    try:
        salt, want = _unb64(parts[2]), _unb64(parts[3])
    except (binascii.Error, ValueError):
        return False
    got = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, int(parts[1]), len(want))
    return hmac.compare_digest(got, want)


# Keeps unknown-email logins as slow as wrong-password ones, so timing does not
# reveal which accounts exist.
_DUMMY_HASH = hash_password("cortex-no-such-account")


def check_no_password(password: str) -> bool:
    check_password(_DUMMY_HASH, password)
    return False
