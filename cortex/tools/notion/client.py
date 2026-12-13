"""A thin Notion REST client: a pinned API version, a typed error, and the page and block fetches
the two read tools are built on.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import datetime
from decimal import Decimal
from typing import Any
from urllib.parse import quote

import httpx

from cortex.tools.base import InvalidArgumentError
from cortex.tools.notion.blocks import Block, RichText, as_text, block_from_json, flatten_plain
from cortex.tools.transport import Client as Transport
from cortex.tools.transport import permanent_status, redact_urls

logger = logging.getLogger(__name__)

API_BASE_URL = "https://api.notion.com"
# Pinned rather than tracked: Notion versions its API by date and changes
# response shapes between them — 2026-03-11 is the one that renamed `archived`.
API_VERSION = "2026-03-11"
# Notion documents roughly three requests per second per integration, so the
# throttle sits just under it rather than discovering the limit by being told.
DEFAULT_MIN_INTERVAL = 0.350

DEFAULT_SEARCH_RESULTS = 10
MAX_SEARCH_RESULTS = 25
# 100 is Notion's maximum page size for block children.
BLOCK_PAGE_SIZE = 100
# Depth 1 is the page's own children, depth 2 the content of nested bullets and
# toggles; deeper multiplies requests for text that is almost always incidental.
MAX_BLOCK_DEPTH = 2
# Bounds one page read: a document appended to for a year would otherwise cost
# hundreds of requests and blow the prompt budget in a single observation.
MAX_BLOCKS_PER_PAGE = 400
# Ceiling on one indexing crawl of the workspace.
INDEX_MAX_PAGES = 400

ID_PATTERN = re.compile(
    r"^[0-9a-fA-F]{32}$"
    r"|^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)


class NotionAPIError(Exception):
    """A non-2xx response from Notion."""

    def __init__(self, status_code: int, code: str = "", message: str = "") -> None:
        self.status_code = status_code
        self.code = code
        self.message = message
        super().__init__(self._render())

    def _render(self) -> str:
        rendered = f"notion: HTTP {self.status_code}"
        if self.code:
            rendered += f" ({self.code})"
        if self.message:
            # Redacted because Notion's message can echo the request back, and
            # this text is persisted and shown.
            rendered += f": {redact_urls(self.message)}"
        if self.not_found():
            rendered += (
                " — for an integration token this usually means the page exists but has "
                "not been shared with the integration"
            )
        return rendered

    def not_found(self) -> bool:
        """Notion could not find the object, or will not admit that it can."""
        return self.status_code == 404 or self.code == "object_not_found"

    def permanent(self) -> bool:
        return permanent_status(self.status_code)


def parse_api_error(status: int, raw: bytes) -> Exception:
    """Extract Notion's `{code, message}` error shape from a failure response."""
    try:
        body = json.loads(raw)
    except ValueError:
        # Not JSON at all — a gateway's HTML error page, say.
        return NotionAPIError(status)
    if not isinstance(body, Mapping):
        return NotionAPIError(status)
    return NotionAPIError(status, as_text(body.get("code")), as_text(body.get("message")))


@dataclass(frozen=True)
class Page:
    """A Notion page, narrowed to the fields Cortex reads."""

    id: str = ""
    url: str = ""
    last_edited_time: str = ""
    in_trash: bool = False
    title: str = ""
    # "- name: value" lines for a database row's non-title properties.
    properties_markdown: str = ""

    @property
    def display_title(self) -> str:
        """An untitled page is real — Notion makes one on every "new page" —
        and an empty heading would render as a citation with no label."""
        return self.title or "(untitled)"

    @classmethod
    def from_json(cls, raw: Mapping[str, Any]) -> Page:
        properties = raw.get("properties")
        return cls(
            id=as_text(raw.get("id")),
            url=as_text(raw.get("url")),
            last_edited_time=as_text(raw.get("last_edited_time")),
            in_trash=bool(raw.get("in_trash")),
            title=_title_of(properties if isinstance(properties, Mapping) else {}),
            properties_markdown=_properties_markdown(
                properties if isinstance(properties, Mapping) else {}
            ),
        )


def _properties_markdown(properties: Mapping[str, Any]) -> str:
    """A database row usually keeps its whole record in properties (a people list or tracker
    leaves the body empty), so the common types are read.
    """
    lines = []
    for name in sorted(properties):
        prop = properties[name]
        if not isinstance(prop, Mapping) or prop.get("type") == "title":
            continue
        text = _property_text(prop)
        if text:
            lines.append(f"- {name}: {text}\n")
    return "".join(lines)


def _property_text(prop: Mapping[str, Any]) -> str:
    """One property as one line, or "" when empty or not worth the tokens
    (relations and rollups are ids, files are links)."""
    kind = prop.get("type")
    value = prop.get(kind) if isinstance(kind, str) else None
    if kind == "rich_text":
        return flatten_plain([RichText.from_json(s) for s in value or [] if isinstance(s, Mapping)])
    if kind == "number":
        return _number(value)
    if kind in ("select", "status"):
        return as_text(value.get("name")) if isinstance(value, Mapping) else ""
    if kind in ("multi_select", "people"):
        names = [as_text(v.get("name")) for v in value or [] if isinstance(v, Mapping)]
        return ", ".join(n for n in names if n)
    if kind == "date" and isinstance(value, Mapping):
        start, end = as_text(value.get("start")), as_text(value.get("end"))
        return f"{start} → {end}" if end else start
    if kind in ("email", "phone_number", "url"):
        return as_text(value)
    if kind == "checkbox":
        return _boolean(value)
    if kind == "formula" and isinstance(value, Mapping):
        inner = value.get("type")
        if inner == "string":
            return as_text(value.get("string"))
        if inner == "number":
            return _number(value.get("number"))
        if inner == "boolean":
            return _boolean(value.get("boolean"))
    return ""


def _number(value: Any) -> str:
    """Plain decimal, shortest form, as Go's FormatFloat(f, 'f', -1) writes it."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return ""
    if isinstance(value, int) or value.is_integer():
        return str(int(value))
    return format(Decimal(repr(value)), "f")


def _boolean(value: Any) -> str:
    return ("true" if value else "false") if isinstance(value, bool) else ""


def _title_of(properties: Mapping[str, Any]) -> str:
    """Read the title property. A page parented by a data source has many
    properties, of which only the title is worth spending tokens on."""
    for prop in properties.values():
        if not isinstance(prop, Mapping) or prop.get("type") != "title":
            continue
        spans = prop.get("title")
        text = flatten_plain(
            [
                RichText.from_json(s)
                for s in (spans if isinstance(spans, list) else [])
                if isinstance(s, Mapping)
            ]
        )
        if text:
            return text
    return ""


def normalize_id(value: str) -> str:
    """Validate a page or block id and render it lower-case and dashed."""
    trimmed = value.strip()
    # A pasted URL ends in the id: take the last path segment, then strip a
    # title slug only when what follows the final dash is itself a 32-hex id.
    trimmed = trimmed.rsplit("/", 1)[-1].removesuffix("?pvs=4")
    if not ID_PATTERN.match(trimmed):
        candidate = trimmed.rsplit("-", 1)[-1]
        if ID_PATTERN.match(candidate):
            trimmed = candidate

    if not ID_PATTERN.match(trimmed):
        raise InvalidArgumentError(
            f"{value!r} is not a valid Notion page id; expected a UUID like "
            "3c34fab1-2b9b-80d6-8cfb-c64d5b8cebe0, which notion_search returns for every result"
        )

    compact = trimmed.replace("-", "").lower()
    return f"{compact[0:8]}-{compact[8:12]}-{compact[12:16]}-{compact[16:20]}-{compact[20:32]}"


def parse_notion_time(value: str) -> datetime | None:
    """Parse an ISO-8601 timestamp. None rather than a zero time: a missing
    timestamp should read as unknown rather than as the year 1."""
    trimmed = value.strip()
    if not trimmed:
        return None
    try:
        return datetime.fromisoformat(trimmed)
    except ValueError:
        return None


def format_date(value: str) -> str:
    """Render a timestamp as a bare date, the resolution the agent reasons at.
    An unparseable value falls back to the raw string rather than vanishing."""
    if not value.strip():
        return "unknown"
    parsed = parse_notion_time(value)
    return parsed.strftime("%Y-%m-%d") if parsed else value


class _Budget:
    """A block allowance shared across one page's whole recursion."""

    def __init__(self, remaining: int) -> None:
        self.remaining = remaining


@dataclass(frozen=True)
class Bot:
    """The integration a token authenticates as. `workspace_name` may be empty —
    Notion reports it only for workspace-owned integrations."""

    name: str = ""
    workspace_name: str = ""


class NotionClient:
    """Talks to one Notion workspace."""

    def __init__(
        self,
        *,
        token: str,
        base_url: str = "",
        http_client: httpx.Client | None = None,
        max_retries: int = 0,
        min_interval: float = 0.0,
        max_retry_delay: float = 0.0,
    ) -> None:
        if not token.strip():
            raise ValueError("notion: token is required")

        def authorize(request: httpx.Request) -> None:
            request.headers["Authorization"] = f"Bearer {token}"

        self._http = Transport(
            name="notion",
            base_url=base_url.strip() or API_BASE_URL,
            http_client=http_client,
            max_retries=max_retries,
            min_interval=min_interval or DEFAULT_MIN_INTERVAL,
            max_retry_delay=max_retry_delay,
            headers={"Notion-Version": API_VERSION},
            authorize=authorize,
            parse_error=parse_api_error,
        )

    @property
    def transport(self) -> Transport:
        """The shared transport, for the operator-run seeder."""
        return self._http

    def current_bot(self) -> Bot:
        """The integration this token authenticates as, via GET /v1/users/me."""
        raw = self._http.get("/v1/users/me")
        body = raw if isinstance(raw, Mapping) else {}
        bot = body.get("bot")
        workspace = bot.get("workspace_name") if isinstance(bot, Mapping) else None
        return Bot(
            name=as_text(body.get("name")),
            workspace_name=workspace if isinstance(workspace, str) else "",
        )

    def get_page(self, page_id: str) -> Page:
        raw = self._http.get(f"/v1/pages/{quote(page_id, safe='')}")
        page = Page.from_json(raw if isinstance(raw, Mapping) else {})
        # A body without an id would produce evidence that cannot be cited.
        return page if page.id else replace(page, id=page_id)

    def search_pages(self, query: str, limit: int) -> list[Page]:
        """Run a title search, following the cursor until limit is reached."""
        collected: list[Page] = []
        cursor = ""

        while len(collected) < limit:
            body: dict[str, Any] = {
                "page_size": min(limit - len(collected), 100),
                # Pages only: asking for data sources back would put rows in the
                # results that look like pages with no readable body.
                "filter": {"property": "object", "value": "page"},
                # Most-recently-edited first, so a truncated result set is the
                # currently-relevant end of the workspace.
                "sort": {"direction": "descending", "timestamp": "last_edited_time"},
            }
            if query:
                body["query"] = query
            if cursor:
                body["start_cursor"] = cursor

            response = self._http.post("/v1/search", body)
            page_body: Mapping[str, Any] = response if isinstance(response, Mapping) else {}
            for item in _results(page_body):
                page = Page.from_json(item)
                # Search still returns trashed pages, and reading one would
                # present deleted content as current.
                if page.in_trash:
                    continue
                collected.append(page)

            cursor = as_text(page_body.get("next_cursor"))
            if not page_body.get("has_more") or not cursor:
                break

        logger.debug("notion search complete", extra={"results": len(collected), "limit": limit})
        return collected[:limit]

    def fetch_blocks(self, block_id: str, depth: int = 1) -> tuple[list[Block], bool]:
        """Read a block's children to MAX_BLOCK_DEPTH."""
        return self._fetch_budgeted(block_id, depth, _Budget(MAX_BLOCKS_PER_PAGE))

    def _fetch_budgeted(
        self, block_id: str, depth: int, budget: _Budget
    ) -> tuple[list[Block], bool]:
        collected: list[Block] = []
        truncated = False
        cursor = ""

        while True:
            if budget.remaining <= 0:
                return collected, True

            params: dict[str, Any] = {"page_size": min(BLOCK_PAGE_SIZE, budget.remaining)}
            if cursor:
                params["start_cursor"] = cursor

            response = self._http.get(f"/v1/blocks/{quote(block_id, safe='')}/children", params)
            page_body: Mapping[str, Any] = response if isinstance(response, Mapping) else {}
            for item in _results(page_body):
                budget.remaining -= 1
                block = block_from_json(item)
                if block.has_children and depth < MAX_BLOCK_DEPTH:
                    block.children, child_truncated = self._fetch_budgeted(
                        block.id, depth + 1, budget
                    )
                    truncated = truncated or child_truncated
                collected.append(block)

            cursor = as_text(page_body.get("next_cursor"))
            if not page_body.get("has_more") or not cursor:
                break

        return collected, truncated


def _results(body: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """The `results` array, with anything that is not an object dropped."""
    results = body.get("results")
    if not isinstance(results, list):
        return []
    return [item for item in results if isinstance(item, Mapping)]
