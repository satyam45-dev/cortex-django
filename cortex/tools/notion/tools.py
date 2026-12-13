"""The two read-only Notion tools."""

from __future__ import annotations

import json
import logging
from typing import Any

from cortex.tools.base import EvidenceItem, InvalidArgumentError, Tool, ToolResult, snippet
from cortex.tools.notion.blocks import as_text, blocks_to_markdown
from cortex.tools.notion.client import (
    DEFAULT_SEARCH_RESULTS,
    MAX_BLOCKS_PER_PAGE,
    MAX_SEARCH_RESULTS,
    NotionClient,
    format_date,
    normalize_id,
    parse_notion_time,
)

logger = logging.getLogger(__name__)

SOURCE_NOTION = "notion"

SEARCH_DESCRIPTION = (
    "Search Notion pages by title. Notion holds the written record around the work: "
    "project plans, roadmaps, retro and meeting notes, and the decisions behind them — "
    "including the names of vendors, partners, and people that tickets refer to only "
    "obliquely. Matches on page TITLE only, not body text, so search broad terms "
    '("Atlas plan", "retro") and then read the page. Returns page id, title, last edited '
    "date, and URL, most recently edited first; an empty query lists every page this "
    "integration can see. Call notion_get_page with an id to read the contents."
)

# A title-only search coming back empty is a statement about titles and sharing,
# not about whether the workspace records the fact.
SEARCH_EMPTY_NOTE = (
    "Note: Notion search matches page TITLES, not the text inside pages, and it only "
    "sees pages shared with this integration. A page discussing the topic can exist "
    "under a title that does not mention it. Before concluding the workspace has "
    "nothing, retry with a broader term, or search with an empty query to list every "
    "page available and pick by hand."
)

GET_PAGE_DESCRIPTION = (
    "Read a Notion page's full contents as markdown, given its page id from notion_search. "
    "Use this after a search: search returns only titles, and the facts worth having — "
    "dates, owners, vendor names, decisions and their reasons — are in the body. "
    "Nested content is included two levels deep."
)


def new_tools(client: NotionClient) -> list[Tool]:
    """Build the Notion tool set backed by `client`."""
    return [NotionSearchTool(client), NotionGetPageTool(client)]


def _arguments(args: str) -> dict[str, Any]:
    """Decode the raw JSON the model produced. The loop has already validated it
    against the schema, so this only guards against a non-object payload."""
    try:
        decoded = json.loads(args or "{}")
    except ValueError as exc:
        raise InvalidArgumentError(f"notion: arguments were not valid JSON: {exc}") from exc
    if not isinstance(decoded, dict):
        raise InvalidArgumentError("notion: arguments must be a JSON object")
    return decoded


def _limit(value: object) -> int:
    """Clamp max_results, falling back to the default for anything unusable."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return DEFAULT_SEARCH_RESULTS
    return min(value, MAX_SEARCH_RESULTS)


class NotionSearchTool:
    """notion_search — title search across the pages shared with the integration."""

    def __init__(self, client: NotionClient) -> None:
        self._client = client

    @property
    def name(self) -> str:
        return "notion_search"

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
                        "Words expected in the page title, e.g. Atlas plan. An empty query "
                        "lists all pages the integration can see."
                    ),
                },
                "max_results": {
                    "type": "integer",
                    "description": f"Maximum pages to return (1-{MAX_SEARCH_RESULTS}, default "
                    f"{DEFAULT_SEARCH_RESULTS})",
                    "minimum": 1,
                    "maximum": MAX_SEARCH_RESULTS,
                },
            },
        }

    def execute(self, args: str) -> ToolResult:
        payload = _arguments(args)
        query = as_text(payload.get("query")).strip()
        limit = _limit(payload.get("max_results"))

        pages = self._client.search_pages(query, limit)
        if not pages:
            return ToolResult(
                content=f'No Notion pages matched "{query}".\n\n{SEARCH_EMPTY_NOTE}',
                evidence=(),
            )

        lines = [f'{len(pages)} Notion page(s) matching "{query}":']
        evidence: list[EvidenceItem] = []
        for page in pages:
            line = (
                f"{page.display_title} — id: {page.id}; "
                f"last edited: {format_date(page.last_edited_time)}; url: {page.url}"
            )
            lines.append(line)
            evidence.append(
                EvidenceItem(
                    source=SOURCE_NOTION,
                    external_id=page.id,
                    title=page.title,
                    url=page.url,
                    snippet=snippet(line),
                    timestamp=parse_notion_time(page.last_edited_time),
                )
            )
        if len(pages) == limit:
            lines.append(f"(result limit of {limit} reached — there may be more pages)")

        return ToolResult(content="\n".join(lines), evidence=tuple(evidence))


class NotionGetPageTool:
    """notion_get_page — one page's body, flattened to markdown."""

    def __init__(self, client: NotionClient) -> None:
        self._client = client

    @property
    def name(self) -> str:
        return "notion_get_page"

    @property
    def description(self) -> str:
        return GET_PAGE_DESCRIPTION

    @property
    def schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "page_id": {
                    "type": "string",
                    "description": (
                        "The page id from notion_search, e.g. 3c34fab1-2b9b-80d6-8cfb-c64d5b8cebe0"
                    ),
                }
            },
            "required": ["page_id"],
        }

    def execute(self, args: str) -> ToolResult:
        payload = _arguments(args)
        page_id = normalize_id(as_text(payload.get("page_id")))

        page = self._client.get_page(page_id)
        blocks, truncated = self._client.fetch_blocks(page_id)
        logger.debug(
            "notion page read",
            extra={"page_id": page_id, "blocks": len(blocks), "truncated": truncated},
        )

        markdown = blocks_to_markdown(blocks)
        # A database row keeps its record in properties; put them first.
        if page.properties_markdown:
            markdown = ("Properties:\n" + page.properties_markdown + "\n" + markdown).strip()
        markdown = markdown or "(this page has no readable text content)"
        content = (
            f"# {page.display_title}\n"
            f"(Notion page {page.id}, last edited {format_date(page.last_edited_time)})\n\n"
            f"{markdown}"
        )
        if truncated:
            content += (
                f"\n\n(page truncated at {MAX_BLOCKS_PER_PAGE} blocks — "
                "it continues beyond what is shown)"
            )

        return ToolResult(
            content=content,
            evidence=(
                EvidenceItem(
                    source=SOURCE_NOTION,
                    external_id=page.id,
                    title=page.title,
                    url=page.url,
                    snippet=snippet(markdown),
                    timestamp=parse_notion_time(page.last_edited_time),
                ),
            ),
        )
