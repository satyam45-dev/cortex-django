"""The Gmail half of a connection: the Web OAuth client, shaped for the gmail package, and the
live check that proves a fresh token reads its own mailbox.
"""

from __future__ import annotations

from cortex import auth as oauth
from cortex.tools.gmail import Credentials, GmailClient, Token, TokenSource


def google_credentials(token_url: str = "") -> Credentials:
    """The sign-in Web OAuth client: per-user Gmail refresh tokens are minted
    against it and refresh through it."""
    client = oauth.google_client()
    return Credentials(
        client_id=client.client_id,
        client_secret=client.client_secret,
        auth_uri=client.auth_url,
        token_uri=token_url or client.token_url,
    )


def build_token_source(token: Token) -> TokenSource:
    """No token path and no write-back: Google rotates a refresh token only on
    re-consent, which flows through the connect callback and re-stores anyway."""
    return TokenSource(credentials=google_credentials(), token=token)


def build_client(source: TokenSource, *, base_url: str = "") -> GmailClient:
    """A client on one user's own mailbox."""
    return GmailClient(token_source=source, allow_unscoped=True, base_url=base_url)


def validate_gmail(token: Token, *, base_url: str = "") -> str:
    """Prove an exchanged token reads its mailbox and return the address."""
    return build_client(build_token_source(token), base_url=base_url).user_email()
