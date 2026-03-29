"""A thin Gmail REST client, and the scope pin that keeps it off the rest of the
mailbox.

Thin for the same reason the other integrations are: a Gmail message is a MIME
tree with far more structure than the model needs, and every byte handed to it
is paid for again on each later iteration of the agent loop.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Mapping
from typing import Any
from urllib.parse import quote

import httpx

from cortex.tools.base import InvalidArgumentError
from cortex.tools.gmail.mime import Message
from cortex.tools.gmail.oauth import TokenProvider
from cortex.tools.transport import Client, TransportError, permanent_status, redact_urls

logger = logging.getLogger(__name__)

API_BASE_URL = "https://gmail.googleapis.com"
MESSAGES_PATH = "/gmail/v1/users/me/messages"
PROFILE_PATH = "/gmail/v1/users/me/profile"

# Gmail's per-user quota is generous, but a search that fans out into one
# metadata fetch per hit is exactly the burst shape that trips it.
DEFAULT_MIN_INTERVAL = 0.100

# 500 is Gmail's maximum page size; the crawl ceiling is separate.
LIST_PAGE_SIZE = 500
INDEX_MAX_MESSAGES = 400

SCOPE_REQUIRED = (
    "gmail: query_scope is required — an unscoped client could search the whole mailbox"
)
SCOPE_CONTRADICTED = "gmail: allow_unscoped contradicts a non-empty query_scope — pick one"

# Ids are interpolated into request paths, so they are validated rather than
# merely escaped, and the model gets a precise correction when it passes prose.
MESSAGE_ID_PATTERN = re.compile(r"^[0-9a-fA-F]{1,32}$")


class GmailAPIError(Exception):
    """A non-2xx response from Gmail. Google's own message is worth surfacing:
    a malformed query comes back explained, and the model can fix it."""

    def __init__(self, status_code: int, status: str = "", message: str = "") -> None:
        self.status_code = status_code
        self.status = status
        self.message = message
        # Redacted because Google's message can echo the request back, and this
        # text is persisted and shown.
        if status and message:
            rendered = f"gmail: HTTP {status_code} ({status}): {redact_urls(message)}"
        elif message:
            rendered = f"gmail: HTTP {status_code}: {redact_urls(message)}"
        else:
            rendered = f"gmail: HTTP {status_code}"
        super().__init__(rendered)

    def not_found(self) -> bool:
        return self.status_code == 404

    def permanent(self) -> bool:
        return permanent_status(self.status_code)


def parse_api_error(status: int, raw: bytes) -> Exception:
    """Extract Google's error envelope; the request URL is never included."""
    try:
        body = json.loads(raw or b"{}")
    except ValueError:
        return GmailAPIError(status)
    envelope = body.get("error") if isinstance(body, dict) else None
    if not isinstance(envelope, dict):
        return GmailAPIError(status)
    code = envelope.get("status")
    message = envelope.get("message")
    return GmailAPIError(
        status,
        code if isinstance(code, str) else "",
        message if isinstance(message, str) else "",
    )


def parens_balanced(query: str) -> bool:
    """Whether parentheses outside quoted runs are matched.

    Quoted runs are skipped because a parenthesis inside them is literal text —
    `subject:"Q2 plan (draft)"` is an ordinary search and must not be rejected.
    """
    depth = 0
    in_quote = False
    for character in query:
        if character == '"':
            in_quote = not in_quote
        elif character == "(" and not in_quote:
            depth += 1
        elif character == ")" and not in_quote:
            depth -= 1
            if depth < 0:
                return False
    return depth == 0 and not in_quote


def normalize_message_id(message_id: str) -> str:
    trimmed = message_id.strip()
    if not MESSAGE_ID_PATTERN.match(trimmed):
        raise InvalidArgumentError(
            f"{message_id!r} is not a valid Gmail message id; expected the hexadecimal id "
            "gmail_search returns for every result, e.g. 18f2a3b4c5d6e7f8"
        )
    return trimmed


def web_url(message_id: str) -> str:
    """The human-facing URL, so a citation can be clicked through to the original."""
    return f"https://mail.google.com/mail/u/0/#all/{message_id}"


class GmailClient:
    """Talks to one Gmail mailbox, pinned to one query scope.

    Cortex reads a real mailbox and any signed-in account can drive the agent,
    so the pin to a label is a structural property of the client rather than a
    configuration suggestion: construction refuses without it.
    """

    def __init__(
        self,
        *,
        token_source: TokenProvider,
        query_scope: str = "",
        # Legitimate only for a per-user connected mailbox, the connect-flow
        # validator, and the operator-run seeder. Never the demo agent client.
        allow_unscoped: bool = False,
        http_client: httpx.Client | None = None,
        base_url: str = "",
        max_retries: int = 0,
        min_interval: float = 0.0,
        max_retry_delay: float = 0.0,
    ) -> None:
        scope = query_scope.strip()
        if not scope and not allow_unscoped:
            raise ValueError(SCOPE_REQUIRED)
        if scope and allow_unscoped:
            raise ValueError(SCOPE_CONTRADICTED)
        self._query_scope = scope

        def authorize(request: httpx.Request) -> None:
            request.headers["Authorization"] = f"Bearer {token_source.access_token()}"

        self._http = Client(
            name="gmail",
            base_url=base_url or API_BASE_URL,
            http_client=http_client,
            max_retries=max_retries,
            min_interval=min_interval or DEFAULT_MIN_INTERVAL,
            max_retry_delay=max_retry_delay,
            authorize=authorize,
            parse_error=parse_api_error,
        )

    @property
    def transport(self) -> Client:
        """The shared transport, for the operator-run seeder.

        This client is read-only by design, so a writer drives the transport
        directly rather than gaining a mutating method a model could reach.
        """
        return self._http

    @property
    def query_scope(self) -> str:
        """The scope ANDed into every search, empty for an unscoped client. A
        caller that must be one or the other can assert which it built."""
        return self._query_scope

    def scoped_query(self, query: str) -> str:
        """AND the configured scope into a user query.

        The user's query is parenthesized so its own top-level OR cannot escape
        the scope. Wrapping alone is not enough: `) OR from:bank.example (`
        would render as `label:x () OR from:bank.example ()` and read the whole
        mailbox — and the query text is model-produced, from a model that reads
        attacker-influenced tool output. So an unbalanced query is refused.
        """
        trimmed = query.strip()
        if not self._query_scope:
            return trimmed
        if not trimmed:
            return self._query_scope
        if not parens_balanced(trimmed):
            raise InvalidArgumentError(
                "the search query has unbalanced parentheses, which is not allowed while the "
                f"mailbox is scoped to {self._query_scope!r}; rewrite it with matched parentheses"
            )
        return f"{self._query_scope} ({trimmed})"

    def user_email(self) -> str:
        """The address of the authenticated mailbox.

        It doubles as the connect flow's live credential check: an exchanged
        token that cannot read its own profile is never stored.
        """
        profile = self._http.get(PROFILE_PATH)
        address = profile.get("emailAddress") if isinstance(profile, Mapping) else None
        if not isinstance(address, str) or not address:
            raise GmailAPIError(200, message="the profile endpoint returned no address")
        return address

    def get_message(self, message_id: str, message_format: str) -> Message:
        params: dict[str, Any] = {"format": message_format}
        if message_format == "metadata":
            # Without this Gmail returns forty-odd lines of Received:,
            # DKIM-Signature: and X-Google-* per message.
            params["metadataHeaders"] = ["From", "To", "Subject", "Date"]
        raw = self._http.get(f"{MESSAGES_PATH}/{quote(message_id, safe='')}", params)
        return Message.from_json(raw)

    def search_messages(self, query: str, limit: int) -> tuple[list[Message], int]:
        """List matching ids, then fetch each one's metadata.

        Two round trips per result is Gmail's shape, not a choice: the list
        endpoint returns bare ids, and an id alone tells the model nothing about
        which result is worth opening.
        """
        scoped = self.scoped_query(query)
        listing = self._http.get(MESSAGES_PATH, {"q": scoped, "maxResults": limit})

        messages: list[Message] = []
        unavailable = 0
        for message_id in _message_ids(listing):
            if len(messages) >= limit:
                break
            try:
                messages.append(self.get_message(message_id, "metadata"))
            except (GmailAPIError, TransportError):
                # A stale id 404s permanently; failing here would lose nine
                # good results to it and report the source as unavailable.
                logger.warning(
                    "gmail message could not be retrieved", extra={"gmail_id": message_id}
                )
                unavailable += 1
        return messages, unavailable

    def index_query(self) -> str:
        """The crawl's query: everything, narrowed by the same scope every agent
        search goes through."""
        return self.scoped_query("")

    def list_message_ids(self, limit: int = 0) -> list[str]:
        """Page through message ids within the configured scope, for indexing.

        An indexer that ignored the scope would quietly copy the operator's
        personal mail into the vector store, where a citation could surface it.
        """
        ceiling = limit if limit > 0 else INDEX_MAX_MESSAGES
        scoped = self.index_query()
        ids: list[str] = []
        page_token = ""
        while len(ids) < ceiling:
            params: dict[str, Any] = {"maxResults": min(ceiling - len(ids), LIST_PAGE_SIZE)}
            if scoped:
                params["q"] = scoped
            if page_token:
                params["pageToken"] = page_token
            page = self._http.get(MESSAGES_PATH, params)
            found = _message_ids(page)
            ids.extend(found)
            page_token = _next_page_token(page)
            if not page_token or not found:
                break
        return ids[:ceiling]


def _message_ids(listing: Any) -> list[str]:
    if not isinstance(listing, dict):
        return []
    refs = listing.get("messages")
    if not isinstance(refs, list):
        return []
    return [
        ref["id"]
        for ref in refs
        if isinstance(ref, dict) and isinstance(ref.get("id"), str) and ref["id"]
    ]


def _next_page_token(listing: Any) -> str:
    if not isinstance(listing, dict):
        return ""
    token = listing.get("nextPageToken")
    return token if isinstance(token, str) else ""
