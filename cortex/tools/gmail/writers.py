"""The Gmail executor: the only code that can put mail in somebody's outbox.

A separate module from the tools because they are used at different moments by
different code — the tool goes into a run's registry, the writer into the
execution task's, and the task runs when no agent loop exists at all.
"""

from __future__ import annotations

import json
from typing import Any

from cortex.tools import InvalidArgumentError
from cortex.tools.gmail.client import GmailClient, web_url
from cortex.tools.gmail.send import OutgoingMessage, send_message
from cortex.tools.gmail.writetools import ACTION_SEND, WriteConfig, validate_send_payload
from cortex.tools.write import WriteOutcome, Writer, quoted


def new_writers(client: GmailClient, config: WriteConfig) -> list[Writer]:
    """The Gmail executors, built per user from their own connection."""
    return [SendWriter(client, config)]


class SendWriter:
    """Performs an approved `gmail.send`."""

    def __init__(self, client: GmailClient, config: WriteConfig) -> None:
        self._client = client
        self._config = config

    def action(self) -> str:
        return ACTION_SEND

    def execute(self, payload: str) -> WriteOutcome:
        decoded = _decode(payload)
        # Re-validated in FULL, not just the allowlist: a human may have edited
        # the payload, and an edited one has never been through the
        # proposal-time checks at all. Checking one of four was the Go bug — an
        # edit could reintroduce header injection and only the domain list
        # would have objected.
        validate_send_payload(decoded, self._config)

        sender = str(decoded.get("from") or "").strip() or self._config.sender
        message_id, thread_id = send_message(
            self._client,
            OutgoingMessage(
                from_address=sender,
                to=tuple(decoded["to"]),
                cc=tuple(decoded.get("cc") or ()),
                subject=str(decoded["subject"]),
                body=str(decoded.get("body") or ""),
                thread_id=str(decoded.get("thread_id") or ""),
                in_reply_to=str(decoded.get("in_reply_to") or ""),
                references=str(decoded.get("references") or ""),
            ),
        )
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


def _decode(payload: str) -> dict[str, Any]:
    try:
        decoded = json.loads(payload or "{}")
    except ValueError as exc:
        raise InvalidArgumentError(f"gmail: decode approved payload: {exc}") from exc
    if not isinstance(decoded, dict):
        raise InvalidArgumentError("gmail: the approved payload is not a JSON object")
    return decoded
