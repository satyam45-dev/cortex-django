"""Sending mail, and reading the threading facts a reply needs.

Ports `internal/tools/gmail/send.go`. `GmailClient` is read-only by design, so
these drive its transport directly rather than giving it a mutating method a
model could reach: nothing here is callable from a tool, only from a writer.
"""

from __future__ import annotations

import base64
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from email.header import Header
from email.utils import format_datetime, formataddr, parseaddr
from typing import Any
from urllib.parse import quote

from cortex.tools import InvalidArgumentError
from cortex.tools.gmail.client import GmailClient, normalize_message_id
from cortex.tools.gmail.mime import Message

SEND_PATH = "/gmail/v1/users/me/messages/send"

# Wrap base64 bodies at the RFC 2045 line length.
BASE64_LINE = 76


@dataclass(frozen=True)
class OutgoingMessage:
    """A message to send. Every field is resolved before this is built: the
    payload a human approved is exactly what goes out."""

    from_address: str
    to: tuple[str, ...]
    subject: str
    body: str
    cc: tuple[str, ...] = ()
    # Threads the message in the SENDER's mailbox. Empty starts a new thread.
    thread_id: str = ""
    # The RFC 5322 headers every OTHER mail client threads on. Gmail's threadId
    # alone produces a reply that looks threaded to us and orphaned to them.
    in_reply_to: str = ""
    references: str = ""


@dataclass(frozen=True)
class ReplyContext:
    """What a message being replied to contributes to the reply."""

    thread_id: str = ""
    # The original's Message-ID header, which becomes the reply's In-Reply-To.
    message_id: str = ""
    # The original's References chain with its Message-ID appended — the full
    # ancestry, which is what long threads need to nest rather than fan out.
    references: str = ""
    subject: str = ""
    # The original's sender: the natural recipient of a reply.
    to: str = ""


def lookup_reply_context(client: GmailClient, message_id: str) -> ReplyContext:
    """Read the threading facts off a message.

    Called at PROPOSAL time, not at send time: the resolved thread and Message-ID
    become part of the payload a human approves, so what executes is fully
    determined. Resolving it later would let the approved payload and the sent
    message differ.
    """
    identifier = normalize_message_id(message_id)
    raw = client.transport.get(
        f"/gmail/v1/users/me/messages/{quote(identifier, safe='')}",
        {
            "format": "metadata",
            "metadataHeaders": ["Message-ID", "References", "Subject", "From"],
        },
    )
    message = Message.from_json(raw)

    rfc_id = message.header("Message-ID")
    references = message.header("References").strip()
    if not rfc_id:
        # Nothing to thread against. Not an error: the reply still sends, it
        # just starts its own chain, and saying so beats refusing.
        references = ""
    elif not references:
        references = rfc_id
    else:
        references = f"{references} {rfc_id}"

    return ReplyContext(
        thread_id=message.thread_id,
        message_id=rfc_id,
        references=references,
        subject=message.header("Subject"),
        to=message.header("From"),
    )


def send_message(client: GmailClient, msg: OutgoingMessage) -> tuple[str, str]:
    """Deliver a message, returning its new message and thread ids.

    No validation beyond what the wire format requires: by here the message has
    been validated at proposal time, shown to a human in full, and approved.
    """
    raw = build_outgoing(msg, datetime.now(UTC))
    body: dict[str, Any] = {"raw": base64.urlsafe_b64encode(raw.encode()).decode()}
    if msg.thread_id:
        body["threadId"] = msg.thread_id
    sent = client.transport.post(SEND_PATH, body)
    if not isinstance(sent, Mapping):
        return "", ""
    message_id = sent.get("id")
    thread_id = sent.get("threadId")
    return (
        message_id if isinstance(message_id, str) else "",
        thread_id if isinstance(thread_id, str) else "",
    )


def build_outgoing(msg: OutgoingMessage, now: datetime) -> str:
    """Render an `OutgoingMessage` as a raw RFC 5322 message.

    Built by hand rather than through `email.message.EmailMessage` so the header
    order and the encoding choices match the Go build byte for byte.
    """
    to = join_addresses(msg.to)
    if not to:
        raise InvalidArgumentError("gmail: a message needs at least one recipient")
    if not msg.from_address.strip():
        raise InvalidArgumentError("gmail: a message needs a sender")

    body = msg.body.replace("\r\n", "\n").replace("\n", "\r\n")

    lines = [
        f"From: {encode_address(msg.from_address)}",
        f"To: {to}",
    ]
    cc = join_addresses(msg.cc)
    if cc:
        lines.append(f"Cc: {cc}")
    lines.append(f"Subject: {_encode_subject(msg.subject)}")
    lines.append(f"Date: {format_datetime(now)}")
    if msg.in_reply_to.strip():
        lines.append(f"In-Reply-To: {msg.in_reply_to.strip()}")
    if msg.references.strip():
        lines.append(f"References: {msg.references.strip()}")
    lines.append("MIME-Version: 1.0")
    lines.append('Content-Type: text/plain; charset="UTF-8"')

    if body.isascii():
        lines.append("Content-Transfer-Encoding: 7bit")
        return "\r\n".join(lines) + "\r\n\r\n" + body

    lines.append("Content-Transfer-Encoding: base64")
    encoded = base64.b64encode(body.encode()).decode()
    wrapped = [
        encoded[start : start + BASE64_LINE] for start in range(0, len(encoded), BASE64_LINE)
    ]
    return "\r\n".join(lines) + "\r\n\r\n" + "".join(line + "\r\n" for line in wrapped)


def parse_recipients(field: str, addresses: Sequence[str]) -> tuple[str, ...]:
    """Validate and normalise a recipient list.

    Called at proposal time, so a malformed address is a correctable observation
    rather than a failure discovered after a human already approved the message.
    """
    out: list[str] = []
    for address in addresses:
        trimmed = address.strip()
        if not trimmed:
            continue
        name, email = parseaddr(trimmed)
        if not email or "@" not in email or _unsafe(name) or _unsafe(email):
            raise InvalidArgumentError(
                f"gmail: {field} contains {trimmed!r}, which is not a valid email address"
            )
        local, _, domain = email.rpartition("@")
        if not local or not domain or " " in email:
            raise InvalidArgumentError(
                f"gmail: {field} contains {trimmed!r}, which is not a valid email address"
            )
        out.append(formataddr((name, email)) if name else email)
    return tuple(out)


def address_domain(address: str) -> str:
    """The lower-cased domain of an address, for the send allowlist check."""
    _, email = parseaddr(address.strip())
    if not email or "@" not in email:
        raise InvalidArgumentError(f"gmail: {address!r} is not a valid email address")
    domain = email.rpartition("@")[2]
    if not domain:
        raise InvalidArgumentError(f"gmail: {address!r} has no domain")
    return domain.lower()


def join_addresses(addresses: Sequence[str]) -> str:
    """Render an address list as a header value, encoding display names and
    dropping blanks."""
    return ", ".join(encode_address(a.strip()) for a in addresses if a.strip())


def encode_address(address: str) -> str:
    """Encode one address for a header, RFC 2047-encoding a non-ASCII name."""
    name, email = parseaddr(address)
    if not email:
        return address
    if not name:
        return email
    if not name.isascii():
        name = Header(name, "utf-8").encode()
    return formataddr((name, email))


def _encode_subject(subject: str) -> str:
    """Q-encode a non-ASCII subject; leave an ASCII one alone."""
    if subject.isascii():
        return subject
    return Header(subject, "utf-8", header_name="Subject").encode().replace("\n ", " ")


def _unsafe(value: str) -> bool:
    """Control characters in an address are header injection, not a typo."""
    return any(char in value for char in "\r\n")
