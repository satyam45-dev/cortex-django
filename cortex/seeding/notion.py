"""The Notion half of the seeder: the pages that carry what Jira omits.

The fixtures are written as markdown and uploaded as Notion blocks, so this is
the inverse of `cortex.tools.notion.blocks`. The subset is deliberately small —
headings, bullets, numbered items, to-dos, quotes, code fences, dividers,
paragraphs, and inline bold, code and links — and anything else arrives as
literal text rather than silently vanishing.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote

from cortex.seeding import Counts, Progress, SeedError, as_mapping, mappings, text
from cortex.tools.notion import NotionClient, normalize_id
from cortex.tools.transport import Client

logger = logging.getLogger(__name__)

# Notion's limits on children per request and runes per text span.
MAX_BLOCKS_PER_APPEND = 100
MAX_RICH_TEXT_CHARS = 2000

BlockPayload = dict[str, Any]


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


def markdown_to_blocks(markdown: str) -> list[BlockPayload]:
    """Convert the supported markdown subset into Notion blocks."""
    blocks: list[BlockPayload] = []
    code_lines: list[str] = []
    code_language = ""
    in_code = False

    for line in markdown.replace("\r\n", "\n").split("\n"):
        stripped = line.rstrip(" \t")
        content = stripped.strip()

        if content.startswith("```"):
            if in_code:
                blocks.append(_code_block("\n".join(code_lines), code_language))
                in_code, code_lines, code_language = False, [], ""
            else:
                in_code, code_language = True, content.removeprefix("```").strip()
            continue
        if in_code:
            code_lines.append(line)
            continue
        if not content:
            continue

        blocks.append(_line_block(content))

    # An unterminated fence still has content worth keeping.
    if in_code and code_lines:
        blocks.append(_code_block("\n".join(code_lines), code_language))
    return blocks


def _line_block(content: str) -> BlockPayload:
    if content == "---":
        return {"object": "block", "type": "divider", "divider": {}}
    for marker, block_type in (
        ("### ", "heading_3"),
        ("## ", "heading_2"),
        ("# ", "heading_1"),
        ("> ", "quote"),
    ):
        if content.startswith(marker):
            return _text_block(block_type, content.removeprefix(marker))
    if content.startswith("- [ ] "):
        return _text_block("to_do", content[6:], {"checked": False})
    if content.startswith(("- [x] ", "- [X] ")):
        return _text_block("to_do", content[6:], {"checked": True})
    if content.startswith("- "):
        return _text_block("bulleted_list_item", content.removeprefix("- "))
    numbered = _numbered_item(content)
    if numbered is not None:
        return _text_block("numbered_list_item", numbered)
    return _text_block("paragraph", content)


def _numbered_item(content: str) -> str | None:
    """The text of "12. item", or None when the line is not a numbered item."""
    marker, separator, rest = content.partition(". ")
    if not separator or not marker.isdigit():
        return None
    return rest


def _text_block(block_type: str, body: str, extra: Mapping[str, Any] | None = None) -> BlockPayload:
    payload: dict[str, Any] = {"rich_text": text_spans(body)}
    payload.update(extra or {})
    return {"object": "block", "type": block_type, block_type: payload}


def _code_block(code: str, language: str) -> BlockPayload:
    """Notion rejects an unknown language, so anything unrecognized is plain."""
    return {
        "object": "block",
        "type": "code",
        "code": {"rich_text": text_spans(code), "language": language or "plain text"},
    }


@dataclass(frozen=True)
class _Chunk:
    """One styled run of inline text."""

    text: str
    bold: bool = False
    code: bool = False
    link: str = ""


def text_spans(body: str) -> list[dict[str, Any]]:
    """Convert inline markdown into Notion rich-text spans.

    Only **bold**, `code` and [text](url) are recognized; anything else passes
    through as literal characters, so the text still arrives just unstyled.
    """
    spans: list[dict[str, Any]] = []
    for chunk in _split_inline(body):
        for part in _chunked(chunk.text, MAX_RICH_TEXT_CHARS):
            span: dict[str, Any] = {"type": "text", "text": {"content": part}}
            if chunk.link:
                span["text"]["link"] = {"url": chunk.link}
            if chunk.bold or chunk.code:
                span["annotations"] = {"bold": chunk.bold, "code": chunk.code}
            spans.append(span)
    return spans


def _split_inline(body: str) -> list[_Chunk]:
    chunks: list[_Chunk] = []
    plain: list[str] = []

    def flush() -> None:
        if plain:
            chunks.append(_Chunk("".join(plain)))
            plain.clear()

    index = 0
    while index < len(body):
        rest = body[index:]
        if rest.startswith("**"):
            end = body.find("**", index + 2)
            if end >= 0:
                flush()
                chunks.append(_Chunk(body[index + 2 : end], bold=True))
                index = end + 2
                continue
        elif rest.startswith("`"):
            end = body.find("`", index + 1)
            if end >= 0:
                flush()
                chunks.append(_Chunk(body[index + 1 : end], code=True))
                index = end + 1
                continue
        elif rest.startswith("["):
            link = _parse_link(rest)
            if link is not None:
                label, target, width = link
                flush()
                chunks.append(_Chunk(label, link=target))
                index += width
                continue
        plain.append(body[index])
        index += 1

    flush()
    return chunks


def _parse_link(body: str) -> tuple[str, str, int] | None:
    """Read a [label](url) at the start of body, returning its width too."""
    close_bracket = body.find("]")
    if close_bracket < 0 or not body[close_bracket + 1 :].startswith("("):
        return None
    close_paren = body.find(")", close_bracket + 2)
    if close_paren < 0:
        return None
    label = body[1:close_bracket]
    target = body[close_bracket + 2 : close_paren]
    if not label or not target:
        return None
    return label, target, close_paren + 1


def _chunked(body: str, size: int) -> list[str]:
    if len(body) <= size:
        return [body]
    return [body[start : start + size] for start in range(0, len(body), size)]
