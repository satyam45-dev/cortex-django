"""The Gmail executor: the only code that can put mail in somebody's outbox."""

from __future__ import annotations

import json
from typing import Any

from cortex.tools import InvalidArgumentError
from cortex.tools.gmail.client import GmailClient, web_url
from cortex.tools.gmail.send import OutgoingMessage, create_draft, send_message
from cortex.tools.gmail.writetools import (
    ACTION_DRAFT,
    ACTION_SEND,
    WriteConfig,
    validate_send_payload,
)
from cortex.tools.write import WriteOutcome, Writer, quoted


def new_writers(client: GmailClient, config: WriteConfig) -> list[Writer]:
    """The Gmail executors, built per user from their own connection."""
    writers: list[Writer] = [SendWriter(client, config)]
    if config.can_draft:
        writers.append(DraftWriter(client, config))
    return writers


class SendWriter:
    """Performs an approved `gmail.send`."""

    def __init__(self, client: GmailClient, config: WriteConfig) -> None:
        self._client = client
        self._config = config

    def action(self) -> str:
        return ACTION_SEND

    def execute(self, payload: str) -> WriteOutcome:
        decoded = _decode(payload)
        message_id, thread_id = send_message(self._client, _outgoing(decoded, self._config))
        recipients = ", ".join(decoded["to"])
        return WriteOutcome(
            summary=f"the email was sent to {recipients} with the subject {quoted(decoded['subject'])}",
            detail={
                "message_id": message_id,
                "thread_id": thread_id,
                "to": list(decoded["to"]),
                "subject": decoded["subject"],
                "url": web_url(message_id),
            },
        )


class DraftWriter:
    """Performs an approved `gmail.draft`: saves to Drafts, sends nothing."""

    def __init__(self, client: GmailClient, config: WriteConfig) -> None:
        self._client = client
        self._config = config

    def action(self) -> str:
        return ACTION_DRAFT

    def execute(self, payload: str) -> WriteOutcome:
        decoded = _decode(payload)
        draft_id, message_id = create_draft(self._client, _outgoing(decoded, self._config))
        recipients = ", ".join(decoded["to"])
        return WriteOutcome(
            summary=(
                f"a draft to {recipients} with the subject {quoted(decoded['subject'])} "
                "was saved to Drafts"
            ),
            detail={
                "draft_id": draft_id,
                "message_id": message_id,
                "to": list(decoded["to"]),
                "subject": decoded["subject"],
                "url": "https://mail.google.com/mail/u/0/#drafts",
            },
        )


def _outgoing(decoded: dict[str, Any], config: WriteConfig) -> OutgoingMessage:
    # Re-validated in FULL, not just the allowlist: an edited payload has never
    # been through the proposal-time checks, header injection included.
    validate_send_payload(decoded, config)
    return OutgoingMessage(
        from_address=str(decoded.get("from") or "").strip() or config.sender,
        to=tuple(decoded["to"]),
        cc=tuple(decoded.get("cc") or ()),
        subject=str(decoded["subject"]),
        body=str(decoded.get("body") or ""),
        thread_id=str(decoded.get("thread_id") or ""),
        in_reply_to=str(decoded.get("in_reply_to") or ""),
        references=str(decoded.get("references") or ""),
    )


def _decode(payload: str) -> dict[str, Any]:
    try:
        decoded = json.loads(payload or "{}")
    except ValueError as exc:
        raise InvalidArgumentError(f"gmail: decode approved payload: {exc}") from exc
    if not isinstance(decoded, dict):
        raise InvalidArgumentError("gmail: the approved payload is not a JSON object")
    return decoded
