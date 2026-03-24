"""The Notion executors: the two writers that perform approved Notion actions."""

from __future__ import annotations

import json
from typing import Any

from cortex.tools import InvalidArgumentError
from cortex.tools.notion.client import NotionClient, Page
from cortex.tools.notion.index import page_url
from cortex.tools.notion.write import append_to_page, create_page
from cortex.tools.notion.writetools import (
    ACTION_APPEND_TO_PAGE,
    ACTION_CREATE_PAGE,
    block_phrase,
    title_or,
)
from cortex.tools.write import WriteOutcome, Writer, quoted


def new_writers(client: NotionClient) -> list[Writer]:
    """The Notion executors, built per user from their own connection."""
    return [AppendToPageWriter(client), CreatePageWriter(client)]


class _NotionWriter:
    def __init__(self, client: NotionClient) -> None:
        self._client = client


class AppendToPageWriter(_NotionWriter):
    def action(self) -> str:
        return ACTION_APPEND_TO_PAGE

    def execute(self, payload: str) -> WriteOutcome:
        decoded = _decode(payload)
        page_id = str(decoded.get("page_id") or "")
        title = str(decoded.get("page_title") or "")
        blocks = append_to_page(self._client, page_id, str(decoded.get("markdown") or ""))
        return WriteOutcome(
            summary=f"{block_phrase(blocks)} was added to the Notion page {quoted(title_or(title))}",
            detail={
                "page_id": page_id,
                "page_title": title,
                "blocks": blocks,
                "url": page_url(Page(id=page_id)),
            },
        )


class CreatePageWriter(_NotionWriter):
    def action(self) -> str:
        return ACTION_CREATE_PAGE

    def execute(self, payload: str) -> WriteOutcome:
        decoded = _decode(payload)
        title = str(decoded.get("title") or "")
        page_id, url = create_page(
            self._client,
            str(decoded.get("parent_page_id") or ""),
            title,
            str(decoded.get("markdown") or ""),
        )
        return WriteOutcome(
            summary=f"the Notion page {quoted(title)} was created",
            detail={"page_id": page_id, "title": title, "url": url},
        )


def _decode(payload: str) -> dict[str, Any]:
    try:
        decoded = json.loads(payload or "{}")
    except ValueError as exc:
        raise InvalidArgumentError(f"notion: decode approved payload: {exc}") from exc
    if not isinstance(decoded, dict):
        raise InvalidArgumentError("notion: the approved payload is not a JSON object")
    return decoded
