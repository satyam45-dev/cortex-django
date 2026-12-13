"""The two read-only Gmail tools."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from typing import Any

from cortex.tools.base import EvidenceItem, InvalidArgumentError, Tool, ToolResult, snippet
from cortex.tools.gmail.client import GmailClient, normalize_message_id, web_url
from cortex.tools.gmail.mime import Message, extract_body, format_date

logger = logging.getLogger(__name__)

SOURCE_GMAIL = "gmail"

DEFAULT_SEARCH_RESULTS = 10
# Each hit costs its own metadata fetch, so the ceiling bounds both latency and
# prompt budget.
MAX_SEARCH_RESULTS = 25

SEARCH_DESCRIPTION = (
    "Search email using Gmail's own query syntax. Email is where anything from OUTSIDE "
    "the company lives — a vendor announcing a slipped delivery date, a partner changing "
    "terms, a customer escalating — along with the internal threads where decisions were "
    "argued out before they were written down anywhere. When a ticket or a document says "
    "something was communicated, agreed, or announced but does not say what was said, the "
    "original is usually here.\n"
    "WRITING THE QUERY: start with one or two distinctive words that would appear in the "
    "message itself — a company name, a product name, a person's actual address — not a "
    "phrase you expect to see in a subject line. Gmail matches whole words, so `subject:delay` "
    'does NOT match "delayed". Never guess a sender or a domain: filter on from: only with an '
    "address you have actually read somewhere. Operators (from:, to:, subject:, "
    "after:/before: as YYYY/MM/DD, has:attachment) are for narrowing a search that returns too "
    "much, not for the first attempt — an operator-heavy first query is the most common way to "
    "get zero results from a mailbox that contains the answer. If a query with operators "
    "returns nothing, retry with a single bare keyword before concluding anything. That caution "
    "is about operators you invent; an operator that expresses what the user asked for belongs "
    "in the first query.\n"
    "WHAT THE SYNTAX CAN SAY: results come newest first. in:inbox / in:sent pick a folder (alone, "
    "with max_results, they list the latest mail); is:unread, is:starred, has:attachment; "
    "newer_than:2d / older_than:1m for relative time; after:/before: as YYYY/MM/DD for exact "
    "dates; from:/to: match a display name as well as an address; subject:; OR and -word. An "
    "empty query means in:inbox.\n"
    "Returns one compact line per message; call gmail_get_message for the full text. One "
    "message is rarely the whole story — a cause and the decision it led to are usually "
    "separate messages, days apart."
)

GET_MESSAGE_DESCRIPTION = (
    "Read one email in full — headers plus the plain-text body — given a message id from "
    "gmail_search. Search returns only a one-line snippet, and the detail that matters "
    "(the reason given, the date promised, who was copied) is in the body. Expect to read "
    "more than one: the message announcing a problem and the message deciding what to do "
    "about it are usually days apart and from different people, so reading only the first "
    "leaves the question half answered."
)

NO_BODY_NOTICE = (
    "(no plain-text body could be extracted from this message; it may be an "
    "attachment-only or calendar message)"
)

FROM_HTML_NOTICE = "(this message had no plain-text part; the body below was extracted from HTML)"


def new_tools(client: GmailClient) -> list[Tool]:
    """The Gmail tool set backed by `client`."""
    return [GmailSearchTool(client), GmailGetMessageTool(client)]


def _load_args(args: str) -> Mapping[str, Any]:
    """Parse the raw JSON the model produced. The loop validated it against the
    schema, but a tool that trusts that is one provider bug from a crash."""
    try:
        parsed = json.loads(args or "{}")
    except ValueError as exc:
        raise InvalidArgumentError(f"arguments were not valid JSON: {exc}") from exc
    if not isinstance(parsed, Mapping):
        raise InvalidArgumentError("arguments must be a JSON object")
    return parsed


def _string_arg(args: Mapping[str, Any], name: str) -> str:
    value = args.get(name)
    if value is None:
        return ""
    if not isinstance(value, str):
        raise InvalidArgumentError(f"{name} must be a string")
    return value.strip()


def _int_arg(args: Mapping[str, Any], name: str) -> int:
    value = args.get(name)
    if value is None:
        return 0
    if isinstance(value, bool) or not isinstance(value, int):
        raise InvalidArgumentError(f"{name} must be an integer")
    return value


def empty_search_observation(query: str) -> str:
    """The same trap as an empty Jira search, sharpened by Gmail's syntax: an
    unknown operator silently matches nothing rather than erroring."""
    return (
        f"No messages matched the Gmail query: {query}\n\n"
        "Note: this does not establish that no such mail exists, and an empty result is "
        "far more often a query problem than an empty mailbox.\n"
        "- A guessed sender or domain matches nothing. If this query used from: or to: "
        "with an address you have not actually read in a document or another message, "
        "drop that clause entirely.\n"
        '- Gmail matches whole words: subject:delay does not match "delayed". A subject '
        "phrase you expected rather than read will usually miss.\n"
        "- An unrecognized operator or a date that is not YYYY/MM/DD silently returns "
        "nothing rather than erroring.\n"
        "Retry with ONE distinctive bare keyword and no operators at all — a company "
        "name, a product name, a surname. If that also returns nothing, the mailbox "
        "genuinely has no such mail and you can say so."
    )


def format_message_line(message: Message) -> str:
    """One message as a single compact line."""
    return (
        f"{message.id} [{format_date(message.sent_at())}] from: {message.header('From')} — "
        f"{message.subject()} | {snippet(message.snippet)}"
    )


class GmailSearchTool:
    """`gmail_search`: ids and one compact line per hit."""

    def __init__(self, client: GmailClient) -> None:
        self._client = client

    @property
    def name(self) -> str:
        return "gmail_search"

    @property
    def description(self) -> str:
        return SEARCH_DESCRIPTION

    @property
    def schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": (
                        "A Gmail search query, e.g. subject:refunds after:2026/05/01. "
                        "Use in:inbox to list the newest mail."
                    ),
                },
                "max_results": {
                    "type": "integer",
                    "description": "Maximum messages to return (1-25, default 10)",
                    "minimum": 1,
                    "maximum": MAX_SEARCH_RESULTS,
                },
            },
        }

    def execute(self, args: str) -> ToolResult:
        parsed = _load_args(args)
        query = _string_arg(parsed, "query")
        if not query:
            # "Summarize my last 5 emails" has nothing to search for; read it as
            # the newest inbox mail. max_results still bounds it.
            query = "in:inbox"
        limit = _int_arg(parsed, "max_results")
        if limit <= 0:
            limit = DEFAULT_SEARCH_RESULTS
        limit = min(limit, MAX_SEARCH_RESULTS)

        messages, unavailable = self._client.search_messages(query, limit)
        if not messages:
            return ToolResult(content=empty_search_observation(query), evidence=())

        lines = [f"{len(messages)} message(s) matching `{query}`:"]
        evidence: list[EvidenceItem] = []
        for message in messages:
            lines.append(format_message_line(message))
            evidence.append(
                EvidenceItem(
                    source=SOURCE_GMAIL,
                    external_id=message.id,
                    title=message.subject(),
                    url=web_url(message.id),
                    snippet=snippet(message.snippet),
                    timestamp=message.sent_at(),
                )
            )
        if len(messages) == limit:
            lines.append(f"(result limit of {limit} reached — there may be more matches)")
        if unavailable:
            # Stated rather than swallowed: a silently short list reads to the
            # model as the complete set of matches.
            lines.append(
                f"({unavailable} further match(es) could not be retrieved and are not shown)"
            )
        return ToolResult(content="\n".join(lines), evidence=tuple(evidence))


class GmailGetMessageTool:
    """`gmail_get_message`: headers plus one extracted plain-text body."""

    def __init__(self, client: GmailClient) -> None:
        self._client = client

    @property
    def name(self) -> str:
        return "gmail_get_message"

    @property
    def description(self) -> str:
        return GET_MESSAGE_DESCRIPTION

    @property
    def schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "message_id": {
                    "type": "string",
                    "description": "The message id from gmail_search, e.g. 18f2a3b4c5d6e7f8",
                }
            },
            "required": ["message_id"],
        }

    def execute(self, args: str) -> ToolResult:
        message_id = normalize_message_id(_string_arg(_load_args(args), "message_id"))
        message = self._client.get_message(message_id, "full")
        body, from_html = extract_body(message.payload)
        if not body.strip():
            # Beats an empty string, which reads to the model as an empty email
            # rather than as a body that could not be extracted.
            body = NO_BODY_NOTICE

        lines = [f"From: {message.header('From')}"]
        recipient = message.header("To")
        if recipient:
            lines.append(f"To: {recipient}")
        lines.append(f"Date: {format_date(message.sent_at())}")
        lines.append(f"Subject: {message.subject()}")
        lines.append(f"(Gmail message {message.id})")
        if from_html:
            lines.append(FROM_HTML_NOTICE)
        content = "\n".join(lines) + "\n\n" + body

        return ToolResult(
            content=content,
            evidence=(
                EvidenceItem(
                    source=SOURCE_GMAIL,
                    external_id=message.id,
                    title=message.subject(),
                    url=web_url(message.id),
                    snippet=snippet(body),
                    timestamp=message.sent_at(),
                ),
            ),
        )
