"""The Notion half of the seeder: the pages that carry what Jira omits.

The fixtures are written as markdown and uploaded as Notion blocks, so this is
the inverse of `cortex.tools.notion.blocks`. The subset is deliberately small —
headings, bullets, numbered items, to-dos, quotes, code fences, dividers,
paragraphs, and inline bold, code and links — and anything else arrives as
literal text rather than silently vanishing.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote

from cortex.seeding import Counts, Progress, SeedError, as_mapping, mappings, text
from cortex.tools.notion import NotionClient, normalize_id
from cortex.tools.notion.markdown import (
    MAX_BLOCKS_PER_APPEND,
    BlockPayload,
    markdown_to_blocks,
    text_spans,
)
from cortex.tools.transport import Client

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PageFixture:
    title: str
    body: str


def load_pages(raw: Any) -> tuple[PageFixture, ...]:
    """Parse notion.json."""
    pages = tuple(
        PageFixture(title=text(item, "title"), body=text(item, "body"))
        for item in mappings(as_mapping(raw).get("pages"))
    )
    if not pages:
        raise SeedError("notion.json contains no pages")
    for page in pages:
        if not page.title:
            raise SeedError("notion.json contains a page with no title")
    return pages


class NotionWriter:
    """Page authoring. `NotionClient` reads only, so the seeder drives its
    transport, keeping the pinned API version, throttle and error parsing."""

    def __init__(self, client: NotionClient) -> None:
        self._client = client
        self._http: Client = client.transport

    def page_title(self, page_id: str) -> str:
        return self._client.get_page(normalize_id(page_id)).display_title

    def find_child_page(self, parent_id: str, title: str) -> str | None:
        """The id of a direct child page with this title, or None."""
        blocks, _ = self._client.fetch_blocks(normalize_id(parent_id))
        wanted = title.strip().casefold()
        for block in blocks:
            if block.type == "child_page" and block.title.strip().casefold() == wanted:
                return block.id
        return None

    def create_page(self, parent_id: str, page: PageFixture) -> tuple[str, str]:
        """Create a child page and return its id and URL."""
        parent = normalize_id(parent_id)
        blocks = markdown_to_blocks(page.body)
        body: dict[str, Any] = {
            "parent": {"page_id": parent},
            "properties": {"title": {"title": text_spans(page.title)}},
            "children": blocks[:MAX_BLOCKS_PER_APPEND],
        }
        created = as_mapping(self._http.post("/v1/pages", body))
        page_id = text(created, "id")
        if not page_id:
            raise SeedError("notion: the created page came back without an id")
        self._append_blocks(page_id, blocks[MAX_BLOCKS_PER_APPEND:])
        return page_id, text(created, "url")

    def _append_blocks(self, block_id: str, blocks: Sequence[BlockPayload]) -> None:
        """Append blocks, chunked to Notion's per-request limit."""
        target = normalize_id(block_id)
        path = f"/v1/blocks/{quote(target, safe='')}/children"
        for start in range(0, len(blocks), MAX_BLOCKS_PER_APPEND):
            chunk = list(blocks[start : start + MAX_BLOCKS_PER_APPEND])
            self._http.request("PATCH", path, body={"children": chunk}, decode=False)


def seed_notion(
    client: NotionClient,
    parent_page_id: str,
    pages: Sequence[PageFixture],
    *,
    progress: Progress,
) -> Counts:
    """Create each fixture page under the configured parent, skipping any that
    is already there."""
    if not parent_page_id.strip():
        raise SeedError("notion: a parent page id is required — the fixtures are created under it")

    writer = NotionWriter(client)
    parent = normalize_id(parent_page_id)
    progress(f"notion: seeding under {writer.page_title(parent)!r}")

    counts = Counts()
    for page in pages:
        existing = writer.find_child_page(parent, page.title)
        if existing is not None:
            counts.skipped += 1
            progress(f"notion: {page.title!r} already exists, leaving it alone")
            continue
        page_id, url = writer.create_page(parent, page)
        counts.created += 1
        logger.info("notion page created", extra={"page_id": page_id, "url": url})
        progress(f"notion: {page.title!r} created")

    progress(f"notion: {counts}")
    if counts.skipped:
        # Worth saying because it is the case that looks clean and is not: a
        # fixture edited after the first seed is silently not applied.
        progress("notion: existing pages were left unchanged; clear them by hand to rebuild")
    return counts
