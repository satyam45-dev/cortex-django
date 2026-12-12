"""A Django session engine over the `sessions` table the Go backend uses."""

from __future__ import annotations

import hashlib
import secrets
from datetime import timedelta
from typing import Any

from django.contrib.sessions.backends.base import CreateError, SessionBase
from django.utils import timezone

from cortex.auth.session import SESSION_USER_KEY

# Throttles last_seen_at writes, as the Go middleware does.
TOUCH_INTERVAL = timedelta(minutes=5)


def hash_token(token: str) -> bytes:
    return hashlib.sha256(token.encode()).digest()


class SessionStore(SessionBase):
    def _get_new_session_key(self) -> str:
        # 32 random bytes, base64url without padding: Go's NewSessionToken format.
        return secrets.token_urlsafe(32)

    def _validate_session_key(self, key: str | None) -> bool:
        return bool(key) and len(key) == 43  # type: ignore[arg-type]

    def load(self) -> dict[str, Any]:
        from cortex.models import Session

        row = (
            Session.objects.filter(
                token_hash=hash_token(self.session_key or ""), expires_at__gt=timezone.now()
            )
            .values("id", "user_id", "last_seen_at")
            .first()
            if self.session_key
            else None
        )
        if row is None:
            # Unknown, revoked and expired look the same; the key is dropped so a
            # later save starts a fresh session rather than reviving this one.
            self._session_key = None
            return {}
        if timezone.now() - row["last_seen_at"] > TOUCH_INTERVAL:
            Session.objects.filter(id=row["id"]).update(last_seen_at=timezone.now())
        return {SESSION_USER_KEY: str(row["user_id"])}

    def exists(self, session_key: str) -> bool:
        from cortex.models import Session

        return Session.objects.filter(token_hash=hash_token(session_key)).exists()

    def create(self) -> None:
        # Only a key: the row needs a user, so it is written by save() at sign-in.
        self._session_key = self._get_new_session_key()
        self.modified = True

    def save(self, must_create: bool = False) -> None:
        from cortex.models import Session

        if self.session_key is None:
            self.create()
        # The cache, not a load: loading a key with no row yet would discard it.
        user_id = getattr(self, "_session_cache", {}).get(SESSION_USER_KEY)
        if user_id is None:
            return  # an anonymous session is never stored
        token_hash = hash_token(self.session_key or "")
        expires_at = self.get_expiry_date()
        if must_create:
            _, created = Session.objects.get_or_create(
                token_hash=token_hash, defaults={"user_id": user_id, "expires_at": expires_at}
            )
            if not created:
                raise CreateError
            return
        updated = Session.objects.filter(token_hash=token_hash, user_id=user_id).update(
            expires_at=expires_at
        )
        if not updated:
            Session.objects.create(token_hash=token_hash, user_id=user_id, expires_at=expires_at)

    def delete(self, session_key: str | None = None) -> None:
        from cortex.models import Session

        key = session_key or self.session_key
        if key:
            Session.objects.filter(token_hash=hash_token(key)).delete()

    @classmethod
    def clear_expired(cls) -> None:
        from cortex.models import Session

        Session.objects.filter(expires_at__lte=timezone.now()).delete()
