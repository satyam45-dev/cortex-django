"""Gmail MIME extraction: which part becomes the body, and what is done to it."""

from __future__ import annotations

import base64
from datetime import UTC, datetime
from typing import Any

from cortex.tools.gmail.mime import (
    MAX_BODY_CHARS,
    Message,
    extract_body,
    format_date,
    header_value,
    strip_html,
)


def b64(text: str) -> str:
    """Gmail's own encoding: URL-safe base64 with the padding stripped."""
    return base64.urlsafe_b64encode(text.encode()).decode().rstrip("=")


def part(
    mime_type: str,
    text: str = "",
    *,
    filename: str = "",
    encoding: str = "",
    parts: list[dict[str, Any]] | None = None,
    attachment_id: str = "",
) -> dict[str, Any]:
    body: dict[str, Any] = {}
    if text:
        body["data"] = b64(text)
        body["size"] = len(text)
    if attachment_id:
        body["attachmentId"] = attachment_id
    node: dict[str, Any] = {"mimeType": mime_type, "filename": filename, "body": body}
    if encoding:
        node["headers"] = [{"name": "Content-Transfer-Encoding", "value": encoding}]
    if parts is not None:
        node["parts"] = parts
    return node


def message_json(payload: dict[str, Any] | None, **fields: Any) -> dict[str, Any]:
    data: dict[str, Any] = {"id": "18f2a3b4c5d6e7f8", "payload": payload}
    data.update(fields)
    return data


# ------------------------------------------------------------ part choice --


def test_a_multipart_alternative_prefers_the_inline_plain_text_part() -> None:
    payload = part(
        "multipart/alternative",
        parts=[
            part("text/html", "<p>the <b>markup</b> version</p>"),
            part("text/plain", "the plain version"),
        ],
    )
    body, from_html = extract_body(payload)
    assert body == "the plain version"
    assert from_html is False


def test_a_plain_text_part_is_found_at_any_depth() -> None:
    payload = part(
        "multipart/mixed",
        parts=[
            part("application/pdf", filename="contract.pdf", attachment_id="att-1"),
            part("multipart/alternative", parts=[part("text/plain", "buried but inline")]),
        ],
    )
    assert extract_body(payload) == ("buried but inline", False)


def test_an_html_only_message_is_stripped_and_flagged() -> None:
    payload = part(
        "text/html",
        "<html><head><style>p{color:red}</style></head><body>"
        "<p>Delivery slips to&nbsp;June&nbsp;14.</p><p>Sorry &amp; thanks</p></body></html>",
    )
    body, from_html = extract_body(payload)
    assert from_html is True
    assert body == "Delivery slips to June 14.\nSorry & thanks"
    assert "<p>" not in body and "color:red" not in body


def test_a_text_plain_attachment_is_skipped() -> None:
    """A .txt attachment is not the body — returning it would misattribute it."""
    payload = part(
        "multipart/mixed",
        parts=[
            part("text/plain", "attached notes, not the message", filename="notes.txt"),
            part("text/html", "<p>the actual message</p>"),
        ],
    )
    body, from_html = extract_body(payload)
    assert body == "the actual message"
    assert from_html is True


def test_an_attachment_id_part_is_never_fetched() -> None:
    payload = part("multipart/mixed", parts=[part("text/plain", attachment_id="att-9")])
    assert extract_body(payload) == ("", False)


def test_a_payload_with_no_readable_part_yields_an_empty_body() -> None:
    assert extract_body(None) == ("", False)
    assert extract_body(part("text/calendar", "BEGIN:VCALENDAR")) == ("", False)


# --------------------------------------------------------------- decoding --


def test_body_data_in_the_standard_alphabet_also_decodes() -> None:
    """Some clients emit `+/` where Gmail emits `-_`, and padding is optional."""
    raw = base64.b64encode(b"ab?").decode()
    assert "/" in raw
    node = {"mimeType": "text/plain", "filename": "", "body": {"data": raw}}
    assert extract_body(node) == ("ab?", False)


def test_body_data_that_is_not_base64_at_all_yields_no_body() -> None:
    node = {"mimeType": "text/plain", "filename": "", "body": {"data": "not base64 ***"}}
    assert extract_body(node) == ("", False)


def test_quoted_printable_is_decoded_when_a_soft_line_break_is_present() -> None:
    payload = part(
        "text/plain",
        "the sentence continues =\nhere and =3D is an equals sign",
        encoding="quoted-printable",
    )
    assert extract_body(payload) == ("the sentence continues here and = is an equals sign", False)


def test_a_literal_escape_with_no_soft_break_is_left_alone() -> None:
    """Gmail usually decodes the transfer encoding already while still reporting
    it, so the header alone must not be trusted."""
    payload = part("text/plain", "Price =3D 5 USD", encoding="quoted-printable")
    assert extract_body(payload) == ("Price =3D 5 USD", False)


def test_a_soft_break_without_the_header_is_left_alone() -> None:
    payload = part("text/plain", "no header says =\nencoded")
    assert extract_body(payload) == ("no header says =\nencoded", False)


# ------------------------------------------------------------- timestamps --


def test_sent_at_prefers_internal_date_over_a_conflicting_date_header() -> None:
    message = Message.from_json(
        message_json(
            {"headers": [{"name": "Date", "value": "Tue, 2 Jan 2001 03:04:05 +0000"}]},
            internalDate="1717243800000",
        )
    )
    assert message.sent_at() == datetime.fromtimestamp(1_717_243_800, UTC)
    assert format_date(message.sent_at()) == "2024-06-01"


def test_sent_at_falls_back_to_the_date_header_and_then_to_none() -> None:
    headers = [{"name": "Date", "value": "Tue, 2 Jan 2001 03:04:05 -0700 (MST)"}]
    dated = Message.from_json(message_json({"headers": headers}))
    assert dated.sent_at() == datetime(2001, 1, 2, 10, 4, 5, tzinfo=UTC)

    undated = Message.from_json(message_json({"headers": [{"name": "From", "value": "a@b.test"}]}))
    assert undated.sent_at() is None
    assert format_date(undated.sent_at()) == "unknown"


def test_an_unparseable_date_header_is_not_an_error() -> None:
    message = Message.from_json(message_json({"headers": [{"name": "Date", "value": "whenever"}]}))
    assert message.sent_at() is None


# ------------------------------------------------------------- the length --


def test_a_long_body_is_capped_and_says_so() -> None:
    body, _ = extract_body(part("text/plain", "a" * (MAX_BODY_CHARS + 100)))
    assert body.endswith("[message truncated]")
    assert body.startswith("a" * 100)
    assert len(body) == MAX_BODY_CHARS + len("\n\n[message truncated]")


def test_a_body_at_the_cap_is_left_unmarked() -> None:
    body, _ = extract_body(part("text/plain", "a" * MAX_BODY_CHARS))
    assert body == "a" * MAX_BODY_CHARS


# ----------------------------------------------------------------- fields --


def test_headers_are_read_case_insensitively_and_missing_ones_are_empty() -> None:
    headers = [{"name": "sUbJeCt", "value": "  Q2 plan  "}]
    assert header_value(headers, "Subject") == "Q2 plan"
    assert header_value(headers, "To") == ""
    assert header_value(None, "Subject") == ""


def test_a_message_with_no_subject_gets_a_stand_in() -> None:
    assert Message.from_json(message_json({"headers": []})).subject() == "(no subject)"
    assert Message.from_json({}).subject() == "(no subject)"


def test_script_and_style_blocks_do_not_survive_stripping() -> None:
    stripped = strip_html("<script>alert('x')</script><div>words</div><style>a{}</style>")
    assert stripped == "words"
