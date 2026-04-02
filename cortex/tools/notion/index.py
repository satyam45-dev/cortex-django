"""The Notion indexing crawl.

Ports `internal/tools/notion/index.go`. It lives here rather than in `cortex.rag`
so it can reuse the same client helpers the tools do — `search_pages`,
`fetch_blocks`, `blocks_to_markdown`. Duplicating that pagination and block
flattening in the RAG layer would mean two implementations of "read a Notion
page" that drift, and the indexed copy would stop matching the live one.
"""

from __future__ import annotations

import logging
from urllib.parse import quote

from cortex.tools.base import Document
from cortex.tools.notion.blocks import blocks_to_markdown
from cortex.tools.notion.client import MAX_BLOCK_DEPTH, NotionClient, Page, parse_notion_time
from cortex.tools.notion.tools import SOURCE_NOTION

logger = logging.getLogger(__name__)

INDEX_MAX_PAGES = 400


class NotionSource:
    """Adapts a `NotionClient` to the indexing pipeline."""

    def __init__(self, client: NotionClient, limit: int = 0) -> None:
        self._client = client
        self._limit = limit if limit > 0 else INDEX_MAX_PAGES

    def name(self) -> str:
        return SOURCE_NOTION

    def fetch_all(self) -> list[Document]:
        """Crawl every page the integration can see.

        An empty query is Notion's "everything shared with this integration",
        most-recently-edited first, so a capped crawl keeps the current end of
        the workspace. A page that fails to read is skipped rather than failing
        the crawl — one trashed page should not cost the whole index.
        """
        documents: list[Document] = []
        for page in self._client.search_pages("", self._limit):
            try:
                blocks, truncated = self._client.fetch_blocks(page.id, MAX_BLOCK_DEPTH)
            except Exception as exc:
                logger.warning(
                    "notion: skipping a page that could not be read for indexing",
                    extra={"page_id": page.id, "error": str(exc)},
                )
                continue

            body = blocks_to_markdown(blocks)
            if not body.strip() and not page.title:
                continue

            metadata: dict[str, object] = {"last_edited_time": page.last_edited_time}
            if truncated:
                # Recorded, not hidden: a chunk of a cut-off page is still useful,
                # but a reader should see that the page continues.
                metadata["truncated"] = True

            documents.append(
                Document(
                    source=SOURCE_NOTION,
                    external_id=page.id,
                    title=page.title,
                    url=page_url(page),
                    content=f"# {page.title}\n\n{body}",
                    metadata=metadata,
                    timestamp=parse_notion_time(page.last_edited_time),
                )
            )
        return documents


def page_url(page: Page) -> str:
    """Falls back to the canonical URL form when search omits it."""
    if page.url:
        return page.url
    return "https://www.notion.so/" + quote(page.id.replace("-", ""), safe="")
