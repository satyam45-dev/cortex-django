"""Page authoring: appending markdown to a page, and creating a child page.

Ports `internal/tools/notion/write.go`. `NotionClient` reads only, so these
drive its transport directly — nothing a model can invoke reaches this module.

Notably absent: anything that replaces or removes existing content. Appending
can be judged by a human reading the addition; replacing a page means destroying
text somebody else wrote, which no approval dialog makes safe enough to offer.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any
from urllib.parse import quote

from cortex.tools import InvalidArgumentError
from cortex.tools.notion.client import NotionAPIError, NotionClient, normalize_id
from cortex.tools.notion.markdown import MAX_BLOCKS_PER_APPEND, markdown_to_blocks, text_spans

BlockPayload = dict[str, Any]

CAPABILITY_MESSAGE = (
    'notion refused the write: the integration lacks the "Insert content" / "Update content" '
    "capability. Grant it in Notion under Settings → Connections → your integration → "
    "Capabilities, then try again"
)


def block_count(markdown: str) -> int:
    """How many Notion blocks a markdown body will produce."""
    return len(markdown_to_blocks(markdown))


def page_title(client: NotionClient, page_id: str) -> str:
    """One page's title. Doubles as the existence-and-access check: for an
    integration token a missing page almost always means it was never shared."""
    return client.get_page(normalize_id(page_id)).title


def append_to_page(client: NotionClient, page_id: str, markdown: str) -> int:
    """Append markdown to the end of a page, reporting how many blocks landed.

    Takes markdown rather than blocks because an approved payload is markdown a
    human read: a caller cannot pass blocks that nobody saw.
    """
    identifier = normalize_id(page_id)
    blocks = markdown_to_blocks(markdown)
    if not blocks:
        raise InvalidArgumentError(
            f"notion: nothing to append to {identifier} — the markdown is empty"
        )
    _append_blocks(client, identifier, blocks)
    return len(blocks)


def create_page(client: NotionClient, parent_id: str, title: str, markdown: str) -> tuple[str, str]:
    """Create a child page and return its id and URL."""
    parent = normalize_id(parent_id)
    blocks = markdown_to_blocks(markdown)
    body: dict[str, Any] = {
        "parent": {"page_id": parent},
        "properties": {"title": {"title": text_spans(title)}},
        "children": blocks[:MAX_BLOCKS_PER_APPEND],
    }
    try:
        created = client.transport.post("/v1/pages", body)
    except NotionAPIError as exc:
        raise write_capability_error(exc) from exc
    if not isinstance(created, dict):
        raise NotionAPIError(200, message="the created page came back without a body")
    page_id = str(created.get("id") or "")
    if not page_id:
        raise NotionAPIError(200, message="the created page came back without an id")
    _append_blocks(client, page_id, blocks[MAX_BLOCKS_PER_APPEND:])
    return page_id, str(created.get("url") or "")


def _append_blocks(client: NotionClient, block_id: str, blocks: Sequence[BlockPayload]) -> None:
    """Append blocks, chunked to Notion's per-request limit of 100."""
    if not blocks:
        return
    target = normalize_id(block_id)
    path = f"/v1/blocks/{quote(target, safe='')}/children"
    for start in range(0, len(blocks), MAX_BLOCKS_PER_APPEND):
        chunk = list(blocks[start : start + MAX_BLOCKS_PER_APPEND])
        try:
            client.transport.request("PATCH", path, body={"children": chunk}, decode=False)
        except NotionAPIError as exc:
            raise write_capability_error(exc) from exc


def write_capability_error(exc: NotionAPIError) -> Exception:
    """Rewrite Notion's permission refusal into an instruction.

    Notion has no endpoint reporting what an integration may do, so a missing
    "Insert content" capability can only surface on the first real attempt — and
    what Notion says then is "restricted_resource", which tells nobody what to
    change.
    """
    if exc.status_code != 403 and exc.code != "restricted_resource":
        return exc
    return NotionAPIError(exc.status_code, exc.code, CAPABILITY_MESSAGE)
