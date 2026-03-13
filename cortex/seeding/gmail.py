"""The Gmail half of the seeder: the fixtures that carry the dates.

Messages are inserted rather than sent. Sending would stamp every one with the
moment the seeder ran, and the whole point of these fixtures is that the
vendor's delay notice sits in June, before the decision it caused.
"""

from __future__ import annotations

import base64
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from email.header import Header
from email.utils import format_datetime
from typing import Any

from cortex.seeding import Counts, Progress, SeedError, as_mapping, mappings, text
from cortex.tools.gmail import GmailClient, Message
from cortex.tools.transport import Client

logger = logging.getLogger(__name__)

MESSAGES_PATH = "/gmail/v1/users/me/messages"
LABELS_PATH = "/gmail/v1/users/me/labels"

LABEL_INBOX = "INBOX"
LABEL_UNREAD = "UNREAD"
LABEL_TRASH = "TRASH"
LABEL_SPAM = "SPAM"

# Substituted with the authenticated mailbox, so no real address is committed.
ME_PLACEHOLDER = "{{me}}"

BASE64_LINE_LENGTH = 76


@dataclass(frozen=True)
class MessageFixture:
    """One fixture email. The date is the point, so an undated one is refused."""

    sender: str
    to: str
    subject: str
    sent_at: datetime
    body: str
    cc: str = ""


@dataclass(frozen=True)
class MailboxFixture:
    label: str
    probe: str
    messages: tuple[MessageFixture, ...]


def load_mailbox(raw: Any) -> MailboxFixture:
    """Parse gmail.json, rejecting a malformed date before anything is written."""
    body = as_mapping(raw)
    messages: list[MessageFixture] = []
    for item in mappings(body.get("messages")):
        subject = text(item, "subject")
        raw_date = text(item, "date")
        try:
            sent_at = datetime.fromisoformat(raw_date)
        except ValueError as exc:
            raise SeedError(
                f"message {subject!r} has an unparseable date {raw_date!r}; "
                "an undated fixture cannot anchor a timeline"
            ) from exc
        messages.append(
            MessageFixture(
                sender=text(item, "from"),
                to=text(item, "to"),
                cc=text(item, "cc"),
                subject=subject,
                sent_at=sent_at,
                body=text(item, "body"),
            )
        )
    if not messages:
        raise SeedError("gmail.json contains no messages")
    return MailboxFixture(
        label=text(body, "label"), probe=text(body, "probe"), messages=tuple(messages)
    )


def normalize_label(name: str) -> str:
    """Gmail matches a label in a query with spaces hyphenated and case folded."""
    return "-".join(name.split()).casefold()


def label_in_scope(query_scope: str) -> str:
    """The label name a `label:x` scope narrows to, empty for any other scope."""
    trimmed = query_scope.strip()
    if not trimmed.casefold().startswith("label:"):
        return ""
    return trimmed[len("label:") :].strip().strip('"')


def substitute_me(address: str, me: str) -> str:
    return address.replace(ME_PLACEHOLDER, me)


def fixture_label_ids(fixture_label_id: str) -> list[str]:
    """The labels every seeded fixture carries.

    INBOX unconditionally: a message inserted with only a custom label is in the
    mailbox but outside what an ordinary search reaches, and the agent has no
    way to phrase its way out of that.
    """
    ids = [LABEL_INBOX, LABEL_UNREAD]
    if fixture_label_id.strip():
        ids.append(fixture_label_id)
    return ids


def build_rfc5322(fixture: MessageFixture) -> str:
    """Render a fixture as a raw MIME message.

    A single text/plain part rather than multipart/alternative: the fixtures
    exist to be read, and the transfer encoding follows the content because
    declaring 7bit over non-ASCII bytes is how accents arrive mangled.
    """
    if not fixture.sender or not fixture.to:
        raise SeedError(f"gmail fixture {fixture.subject!r} needs both From and To")

    body = fixture.body.replace("\r\n", "\n").replace("\n", "\r\n")
    lines = [
        f"From: {encode_address(fixture.sender)}",
        f"To: {encode_address(fixture.to)}",
    ]
    if fixture.cc.strip():
        lines.append(f"Cc: {encode_address(fixture.cc)}")
    lines += [
        f"Subject: {encode_words(fixture.subject)}",
        f"Date: {format_datetime(fixture.sent_at)}",
        "MIME-Version: 1.0",
        'Content-Type: text/plain; charset="UTF-8"',
    ]

    if body.isascii():
        lines.append("Content-Transfer-Encoding: 7bit")
        return "\r\n".join(lines) + "\r\n\r\n" + body

    lines.append("Content-Transfer-Encoding: base64")
    encoded = base64.b64encode(body.encode()).decode("ascii")
    wrapped = [
        encoded[start : start + BASE64_LINE_LENGTH]
        for start in range(0, len(encoded), BASE64_LINE_LENGTH)
    ]
    return "\r\n".join(lines) + "\r\n\r\n" + "\r\n".join(wrapped) + "\r\n"


def encode_words(value: str) -> str:
    """RFC 2047-encode a header value, leaving plain ASCII alone."""
    return value if value.isascii() else Header(value, "utf-8").encode()


def encode_address(address: str) -> str:
    """Encode only the display name: an encoded-word inside angle brackets is
    not a valid address and Gmail rejects the whole message."""
    trimmed = address.strip()
    open_bracket = trimmed.rfind("<")
    if open_bracket <= 0 or not trimmed.endswith(">"):
        return trimmed
    name = trimmed[:open_bracket].strip().strip('"')
    if not name or name.isascii():
        return trimmed
    return f"{encode_words(name)} {trimmed[open_bracket:]}"


class GmailWriter:
    """Label and insert operations. `GmailClient` reads only, so the seeder
    drives its transport and keeps the refreshing OAuth authorizer."""

    def __init__(self, client: GmailClient) -> None:
        self._client = client
        self._http: Client = client.transport

    def user_email(self) -> str:
        """The authenticated mailbox, substituted for the `{{me}}` placeholder."""
        profile = as_mapping(self._http.get("/gmail/v1/users/me/profile"))
        address = text(profile, "emailAddress")
        if not address:
            raise SeedError("gmail: the profile endpoint returned no address")
        return address

    def ensure_label(self, name: str) -> str:
        """The id of the named label, created only when it is absent."""
        listing = as_mapping(self._http.get(LABELS_PATH))
        wanted = name.strip().casefold()
        for label in mappings(listing.get("labels")):
            if text(label, "name").casefold() == wanted:
                return text(label, "id")
        created = as_mapping(
            self._http.post(
                LABELS_PATH,
                {
                    "name": name,
                    "labelListVisibility": "labelShow",
                    "messageListVisibility": "show",
                },
            )
        )
        return text(created, "id")

    def find_by_subject(self, subject: str) -> Message | None:
        """An already-seeded message with this exact subject, or None.

        `in:anywhere` because a fixture seeded before the INBOX fix is invisible
        to a default query; trashed and spammed hits are then filtered back out
        so "delete the fixtures and re-seed" is a repair path rather than a no-op.
        """
        # Gmail has no escape syntax inside a quoted phrase, so a quote in the
        # subject is replaced rather than escaped; the hit is confirmed below.
        quoted = subject.replace('"', " ")
        query = self._client.scoped_query(f'in:anywhere subject:"{quoted}"')
        listing = as_mapping(
            self._http.get(MESSAGES_PATH, {"q": query, "maxResults": 5, "includeSpamTrash": "true"})
        )

        wanted = subject.strip().casefold()
        for ref in mappings(listing.get("messages")):
            message = self._client.get_message(text(ref, "id"), "metadata")
            # Gmail's subject: operator matches words rather than the exact
            # string, so the subject is read back and compared.
            if message.subject().strip().casefold() != wanted:
                continue
            if LABEL_TRASH in message.label_ids or LABEL_SPAM in message.label_ids:
                continue
            return message
        return None

    def insert_message(self, fixture: MessageFixture, label_ids: Sequence[str]) -> str:
        """Place a message in the mailbox, dated by its own Date header."""
        raw = base64.urlsafe_b64encode(build_rfc5322(fixture).encode()).decode("ascii")
        body: dict[str, Any] = {"raw": raw, "labelIds": list(label_ids)}
        # Without this Gmail dates the message "now" and files it at the top of
        # the mailbox whatever its Date header says.
        inserted = as_mapping(
            self._http.request(
                "POST", MESSAGES_PATH, params={"internalDateSource": "dateHeader"}, body=body
            )
        )
        return text(inserted, "id")

    def count_matching(self, query: str) -> int:
        """How many messages a query returns, without fetching any of them."""
        listing = as_mapping(
            self._http.get(MESSAGES_PATH, {"q": self._client.scoped_query(query), "maxResults": 50})
        )
        return len(mappings(listing.get("messages")))


def seed_gmail(
    client: GmailClient,
    mailbox: MailboxFixture,
    *,
    query_scope: str,
    progress: Progress,
) -> Counts:
    """Insert each fixture message that is not already in the mailbox."""
    scope_label = label_in_scope(query_scope)
    if scope_label and normalize_label(scope_label) != normalize_label(mailbox.label):
        raise SeedError(
            f"the configured query scope narrows to label {scope_label!r} but the fixtures are "
            f"labelled {mailbox.label!r}; the agent would never see them"
        )

    writer = GmailWriter(client)
    me = writer.user_email()
    progress(f"gmail: authenticated as {me}")

    label_id = ""
    if mailbox.label:
        label_id = writer.ensure_label(mailbox.label)
        progress(f"gmail: label {mailbox.label!r} ready")
    label_ids = fixture_label_ids(label_id)

    counts = Counts()
    for fixture in mailbox.messages:
        if writer.find_by_subject(fixture.subject) is not None:
            counts.skipped += 1
            continue
        addressed = MessageFixture(
            sender=fixture.sender,
            to=substitute_me(fixture.to, me),
            cc=substitute_me(fixture.cc, me),
            subject=fixture.subject,
            sent_at=fixture.sent_at,
            body=fixture.body,
        )
        message_id = writer.insert_message(addressed, label_ids)
        counts.created += 1
        logger.info("gmail fixture inserted", extra={"gmail_id": message_id})
        progress(f"gmail: inserted {fixture.sent_at:%Y-%m-%d} {fixture.subject}")

    progress(f"gmail: {counts}")
    _verify_reachable(writer, mailbox, progress=progress)
    return counts


def _verify_reachable(writer: GmailWriter, mailbox: MailboxFixture, *, progress: Progress) -> None:
    """Check a fixture can be found the way the agent will look for it.

    The invariant no unit test could catch: the fixtures were present, correct
    and correctly dated, and an ordinary search still could not reach them.
    """
    if not mailbox.probe:
        return
    matches = writer.count_matching(mailbox.probe)
    if matches == 0:
        raise SeedError(
            f"seeded fixtures are not searchable: a plain query for {mailbox.probe!r} returns "
            "nothing. Gmail does not index an inserted message immediately, so wait a minute "
            "and re-run; the re-run probes without inserting anything."
        )
    progress(f"gmail: {matches} fixture(s) reachable by a plain search for {mailbox.probe!r}")
