"""Gmail message shapes and the MIME extraction that finds one plain-text body.

A modern email is a tree — multipart/mixed wrapping multipart/alternative
wrapping a text/plain and a text/html saying the same thing, plus attachments —
and the model needs exactly one of those. So: prefer inline text/plain anywhere
in the tree, fall back to stripped text/html, and never return an attachment.
"""

from __future__ import annotations

import base64
import binascii
import html as html_entities
import logging
import quopri
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any

logger = logging.getLogger(__name__)

# A digest or a long reply chain runs to tens of thousands of characters, and
# the whole thing would be re-charged on every later iteration of the loop.
MAX_BODY_CHARS = 8000

TRUNCATION_MARKER = "\n\n[message truncated]"

_SCRIPT_OR_STYLE = re.compile(
    r"<(script|style)[^>]*>.*?</(script|style)>", re.IGNORECASE | re.DOTALL
)
_BLOCK_BREAK = re.compile(r"<(br|/p|/div|/tr|/h[1-6]|/li)\s*/?>", re.IGNORECASE)
_ANY_TAG = re.compile(r"<[^>]*>", re.DOTALL)
_MANY_BLANK_LINES = re.compile(r"\n{3,}")
# The one artifact ordinary decoded text effectively never contains.
_SOFT_LINE_BREAK = re.compile(r"=\r?\n")


def _text(value: Any) -> str:
    """Coerce a JSON field to a trimmed string, since the wire shape is untyped."""
    return value.strip() if isinstance(value, str) else ""


def header_value(headers: Any, name: str) -> str:
    """Read one header by name, case-insensitively."""
    if not isinstance(headers, Sequence) or isinstance(headers, str | bytes):
        return ""
    wanted = name.lower()
    for header in headers:
        if isinstance(header, Mapping) and _text(header.get("name")).lower() == wanted:
            return _text(header.get("value"))
    return ""


@dataclass(frozen=True)
class Message:
    """One Gmail message, narrowed to the fields Cortex reads."""

    id: str
    thread_id: str
    label_ids: tuple[str, ...]
    snippet: str
    # Gmail's own receipt timestamp, in milliseconds since the epoch, as a
    # JSON string.
    internal_date: str
    payload: Mapping[str, Any] | None

    @classmethod
    def from_json(cls, raw: Any) -> Message:
        data: Mapping[str, Any] = raw if isinstance(raw, Mapping) else {}
        payload = data.get("payload")
        labels = data.get("labelIds")
        return cls(
            id=_text(data.get("id")),
            thread_id=_text(data.get("threadId")),
            label_ids=tuple(_text(item) for item in labels) if isinstance(labels, list) else (),
            snippet=_text(data.get("snippet")),
            internal_date=_text(data.get("internalDate")),
            payload=payload if isinstance(payload, Mapping) else None,
        )

    def header(self, name: str) -> str:
        if self.payload is None:
            return ""
        return header_value(self.payload.get("headers"), name)

    def subject(self) -> str:
        """An empty subject is real and would render as a citation with no label."""
        return self.header("Subject") or "(no subject)"

    def sent_at(self) -> datetime | None:
        """Prefer internalDate: the Date header is written by the sender's client
        and can be wrong, absent, or in a zone nobody expected."""
        try:
            milliseconds = int(self.internal_date)
        except ValueError:
            milliseconds = 0
        if milliseconds > 0:
            return datetime.fromtimestamp(milliseconds / 1000, UTC)
        return parse_mail_date(self.header("Date"))


def parse_mail_date(value: str) -> datetime | None:
    """Parse a Date header with the full RFC 5322 grammar, None when unparseable."""
    trimmed = value.strip()
    if not trimmed:
        return None
    try:
        return parsedate_to_datetime(trimmed)
    except (TypeError, ValueError):
        return None


def format_date(when: datetime | None) -> str:
    """Render a timestamp as a bare date, the resolution the agent reasons at."""
    return when.strftime("%Y-%m-%d") if when is not None else "unknown"


def extract_body(payload: Mapping[str, Any] | None) -> tuple[str, bool]:
    """Return the best plain-text body and whether it came from HTML.

    The flag is surfaced rather than hidden: stripped HTML is a lossy rendering,
    so a quote drawn from it is a paraphrase of the original.
    """
    if payload is None:
        return "", False
    plain = find_part(payload, "text/plain")
    if plain:
        return truncate(plain, MAX_BODY_CHARS), False
    html_body = find_part(payload, "text/html")
    if html_body:
        return truncate(strip_html(html_body), MAX_BODY_CHARS), True
    return "", False


def find_part(part: Mapping[str, Any], mime_type: str) -> str:
    """Depth-first search for the first part of `mime_type` carrying inline content."""
    # An attachment is skipped even when it is text/plain: a .txt attachment is
    # not the body, and returning it would misattribute its contents.
    if not _text(part.get("filename")) and _text(part.get("mimeType")).lower().startswith(
        mime_type
    ):
        decoded = decode_part_body(part)
        if decoded.strip():
            return decoded
    children = part.get("parts")
    if isinstance(children, list):
        for child in children:
            if isinstance(child, Mapping):
                found = find_part(child, mime_type)
                if found:
                    return found
    return ""


def decode_part_body(part: Mapping[str, Any]) -> str:
    """Decode one part's inline body. An `attachmentId` part is never fetched."""
    body = part.get("body")
    if not isinstance(body, Mapping):
        return ""
    data = _text(body.get("data"))
    if not data:
        return ""
    raw = _decode_base64(data)
    if not raw:
        return ""
    encoding = header_value(part.get("headers"), "Content-Transfer-Encoding")
    return maybe_decode_quoted_printable(raw.decode("utf-8", "replace"), encoding)


def _decode_base64(data: str) -> bytes:
    """URL-safe without padding first, then standard: some clients emit `+/`."""
    stripped = data.rstrip("=")
    padded = stripped + "=" * (-len(stripped) % 4)
    try:
        return base64.b64decode(padded, altchars=b"-_", validate=True)
    except (binascii.Error, ValueError):
        pass
    try:
        return base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError):
        logger.warning("gmail part body was not decodable base64")
        return b""


def maybe_decode_quoted_printable(text: str, encoding: str) -> str:
    """Decode only when the header says so AND a soft line break corroborates it.

    Gmail normally decodes the transfer encoding already while still reporting
    it, so trusting the header alone would corrupt any body containing `=XX`.
    """
    if encoding.strip().lower() != "quoted-printable":
        return text
    if not _SOFT_LINE_BREAK.search(text):
        return text
    try:
        return quopri.decodestring(text.encode("utf-8")).decode("utf-8", "replace")
    except (ValueError, binascii.Error):
        return text


def strip_html(input_html: str) -> str:
    """Render an HTML body as rough plain text. Deliberately not a parser: the
    output is only ever read as prose, so only the words have to survive."""
    text = _SCRIPT_OR_STYLE.sub(" ", input_html)
    text = _BLOCK_BREAK.sub("\n", text)
    text = _ANY_TAG.sub("", text)
    text = html_entities.unescape(text)
    # Non-breaking spaces read as ordinary spaces to a human but not to a tokenizer.
    text = text.replace("\u00a0", " ")
    lines = [" ".join(line.split()) for line in text.split("\n")]
    return _MANY_BLANK_LINES.sub("\n\n", "\n".join(lines)).strip()


def truncate(text: str, limit: int) -> str:
    """Cap text, marking that it was cut — without the marker the model reads a
    truncated thread as a complete one."""
    trimmed = text.strip()
    if len(trimmed) <= limit:
        return trimmed
    return trimmed[:limit].strip() + TRUNCATION_MARKER
