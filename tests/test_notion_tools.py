"""The Notion client and its two read tools against a mocked API: the cursor loop, trashed pages,
id normalization, the shared block budget, and what an empty search is allowed to claim.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest

from cortex.tools.base import InvalidArgumentError, Tool, ToolResult
from cortex.tools.notion.client import (
    MAX_BLOCKS_PER_PAGE,
    NotionAPIError,
    NotionClient,
    normalize_id,
)
from cortex.tools.notion.tools import new_tools

PAGE_ID = "3c34fab1-2b9b-80d6-8cfb-c64d5b8cebe0"
OTHER_ID = "5a1b2c3d-4e5f-6071-8293-a4b5c6d7e8f9"
EDITED = "2026-05-04T09:30:00.000Z"


def page_json(
    page_id: str = PAGE_ID,
    title: str = "Atlas Q2 Plan",
    *,
    edited: str = EDITED,
    in_trash: bool = False,
) -> dict[str, Any]:
    return {
        "object": "page",
        "id": page_id,
        "url": f"https://www.notion.so/{page_id.replace('-', '')}",
        "last_edited_time": edited,
        "in_trash": in_trash,
        "properties": {
            "Name": {
                "id": "title",
                "type": "title",
                "title": [{"type": "text", "plain_text": title, "annotations": {}}],
            }
        },
    }


def block_json(
    block_type: str, *, block_id: str = "blk", text: str = "", has_children: bool = False
) -> dict[str, Any]:
    return {
        "object": "block",
        "id": block_id,
        "type": block_type,
        "has_children": has_children,
        block_type: {"rich_text": [{"type": "text", "plain_text": text, "annotations": {}}]},
    }


Children = Callable[[str, httpx.QueryParams], dict[str, Any]]


class FakeNotion:
    """Routes the three endpoints the tools use and records every request."""

    def __init__(
        self,
        *,
        page: dict[str, Any] | None = None,
        searches: Sequence[dict[str, Any]] = (),
        children: Children | None = None,
        page_status: int = 200,
    ) -> None:
        self._page = page
        self._searches = list(searches)
        self._children = children
        self._page_status = page_status
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path
        if path == "/v1/search":
            index = min(len(self.paths("/v1/search")) - 1, len(self._searches) - 1)
            return httpx.Response(200, json=self._searches[index])
        if path.startswith("/v1/pages/"):
            if self._page_status != 200:
                return httpx.Response(self._page_status, json=self._page)
            return httpx.Response(200, json=self._page)
        if path.startswith("/v1/blocks/") and self._children is not None:
            return httpx.Response(200, json=self._children(path.split("/")[3], request.url.params))
        return httpx.Response(404, json={"code": "object_not_found", "message": "no route"})

    def paths(self, prefix: str) -> list[httpx.Request]:
        return [r for r in self.requests if r.url.path.startswith(prefix)]

    def bodies(self, prefix: str) -> list[Any]:
        return [json.loads(r.read()) for r in self.paths(prefix)]


def tools_for(fake: FakeNotion) -> dict[str, Tool]:
    client = NotionClient(
        token="secret-token",
        http_client=httpx.Client(transport=httpx.MockTransport(fake)),
        min_interval=-1,
    )
    return {tool.name: tool for tool in new_tools(client)}


def search(fake: FakeNotion, args: str = '{"query":"atlas"}') -> ToolResult:
    return tools_for(fake)["notion_search"].execute(args)


def get_page(fake: FakeNotion, args: str = f'{{"page_id":"{PAGE_ID}"}}') -> ToolResult:
    return tools_for(fake)["notion_get_page"].execute(args)


# ----------------------------------------------------------- the tool set --


def test_the_tool_set_is_exactly_the_two_read_tools() -> None:
    """There is deliberately no database-rows tool."""
    names = sorted(tools_for(FakeNotion()))
    assert names == ["notion_get_page", "notion_search"]


def test_both_tools_satisfy_the_tool_protocol_and_declare_their_arguments() -> None:
    tools = tools_for(FakeNotion())
    assert all(isinstance(tool, Tool) for tool in tools.values())
    assert "required" not in tools["notion_search"].schema  # empty lists every page
    assert tools["notion_search"].schema["properties"]["max_results"]["maximum"] == 25
    assert tools["notion_get_page"].schema["required"] == ["page_id"]


def test_the_search_description_says_it_matches_titles_only() -> None:
    """A model that thinks this greps page bodies will trust an empty result."""
    assert "TITLE only, not body text" in tools_for(FakeNotion())["notion_search"].description


def test_a_token_is_required() -> None:
    with pytest.raises(ValueError, match="token is required"):
        NotionClient(token="  ")


# --------------------------------------------------------------- search --


def test_search_filters_trashed_pages_and_follows_the_cursor() -> None:
    fake = FakeNotion(
        searches=[
            {
                "results": [
                    page_json(PAGE_ID, "Atlas Q2 Plan"),
                    page_json(OTHER_ID, "Atlas Q2 Plan (old)", in_trash=True),
                ],
                "has_more": True,
                "next_cursor": "cursor-2",
            },
            {
                "results": [page_json(OTHER_ID, "Atlas retro", edited="2026-04-02T08:00:00.000Z")],
                "has_more": False,
                "next_cursor": None,
            },
        ]
    )
    result = search(fake)

    assert [item.external_id for item in result.evidence] == [PAGE_ID, OTHER_ID]
    assert "Atlas Q2 Plan (old)" not in result.content
    assert result.content.startswith('2 Notion page(s) matching "atlas":')
    assert "Atlas Q2 Plan — id: 3c34fab1" in result.content
    assert "last edited: 2026-05-04" in result.content

    first, second = fake.bodies("/v1/search")
    assert first == {
        "page_size": 10,
        "filter": {"property": "object", "value": "page"},
        "sort": {"direction": "descending", "timestamp": "last_edited_time"},
        "query": "atlas",
    }
    # The trashed page freed a slot, so the second page asks for nine.
    assert second["page_size"] == 9
    assert second["start_cursor"] == "cursor-2"


def test_search_pins_the_api_version_and_sends_the_bearer_token() -> None:
    fake = FakeNotion(searches=[{"results": [page_json()], "has_more": False}])
    search(fake)
    sent = fake.requests[0]
    assert sent.headers["Notion-Version"] == "2026-03-11"
    assert sent.headers["Authorization"] == "Bearer secret-token"


def test_an_empty_search_returns_no_evidence_and_the_absence_guidance() -> None:
    """A title-only search coming back empty is not evidence the content is
    absent, and the observation has to say so."""
    fake = FakeNotion(searches=[{"results": [], "has_more": False}])
    result = search(fake, '{"query":"refund policy"}')

    assert result.evidence == ()
    assert 'No Notion pages matched "refund policy".' in result.content
    assert "matches page TITLES, not the text inside pages" in result.content
    assert "only sees pages shared with this integration" in result.content
    assert "Before concluding the workspace has nothing" in result.content


def test_the_result_limit_is_announced_when_it_is_reached() -> None:
    fake = FakeNotion(
        searches=[
            {"results": [page_json(PAGE_ID), page_json(OTHER_ID)], "has_more": False},
        ]
    )
    result = search(fake, '{"query":"atlas","max_results":1}')

    assert len(result.evidence) == 1
    assert "(result limit of 1 reached — there may be more pages)" in result.content
    assert fake.bodies("/v1/search")[0]["page_size"] == 1


def test_an_unusable_max_results_falls_back_to_the_default() -> None:
    fake = FakeNotion(searches=[{"results": [], "has_more": False}])
    search(fake, '{"query":"atlas","max_results":"lots"}')
    assert fake.bodies("/v1/search")[0]["page_size"] == 10


def test_an_empty_query_lists_the_workspace_rather_than_filtering() -> None:
    fake = FakeNotion(searches=[{"results": [page_json()], "has_more": False}])
    search(fake, '{"query":"  "}')
    assert "query" not in fake.bodies("/v1/search")[0]


def test_arguments_that_are_not_a_json_object_are_a_correctable_error() -> None:
    with pytest.raises(InvalidArgumentError):
        search(FakeNotion(), '["atlas"]')
    with pytest.raises(InvalidArgumentError):
        search(FakeNotion(), "{not json")


# ------------------------------------------------------------ get_page --


def simple_children(_: str, params: httpx.QueryParams) -> dict[str, Any]:
    assert params["page_size"] == "100"
    return {
        "results": [
            block_json("heading_1", block_id="b1", text="Decision"),
            block_json("paragraph", block_id="b2", text="Northwind was chosen in April."),
        ],
        "has_more": False,
        "next_cursor": None,
    }


def test_get_page_renders_a_header_the_body_and_one_evidence_item() -> None:
    fake = FakeNotion(page=page_json(), children=simple_children)
    result = get_page(fake)

    assert result.content == (
        "# Atlas Q2 Plan\n"
        f"(Notion page {PAGE_ID}, last edited 2026-05-04)\n\n"
        "# Decision\n"
        "Northwind was chosen in April."
    )
    (item,) = result.evidence
    assert item.source == "notion"
    assert item.external_id == PAGE_ID
    assert item.title == "Atlas Q2 Plan"
    assert item.url.startswith("https://www.notion.so/")
    assert item.snippet.startswith("# Decision Northwind was chosen")
    assert item.timestamp == datetime(2026, 5, 4, 9, 30, tzinfo=UTC)


def test_a_page_with_no_readable_blocks_says_so() -> None:
    fake = FakeNotion(
        page=page_json(),
        children=lambda *_: {"results": [], "has_more": False},
    )
    assert "(this page has no readable text content)" in get_page(fake).content


def test_an_untitled_page_gets_a_label_in_the_rendered_text_only() -> None:
    page = page_json()
    page["properties"] = {}
    fake = FakeNotion(page=page, children=simple_children)
    result = get_page(fake)

    assert result.content.startswith("# (untitled)\n")
    assert result.evidence[0].title == ""


def test_an_id_the_model_invented_never_reaches_notion() -> None:
    """The loop feeds an invalid-argument error straight back as an observation
    the model can correct; a request would be wasted."""
    fake = FakeNotion()
    with pytest.raises(InvalidArgumentError, match="not a valid Notion page id"):
        get_page(fake, '{"page_id":"Atlas Q2 Plan"}')
    assert fake.requests == []


def test_a_page_that_was_never_shared_is_permanent_and_url_free() -> None:
    fake = FakeNotion(
        page={
            "object": "error",
            "status": 404,
            "code": "object_not_found",
            "message": f"Could not find page with ID: {PAGE_ID}.",
        },
        page_status=404,
    )
    with pytest.raises(NotionAPIError) as caught:
        get_page(fake)

    error = caught.value
    assert error.not_found() is True
    assert error.permanent() is True
    assert "not been shared with the integration" in str(error)
    assert "api.notion.com" not in str(error)
    assert "/v1/pages/" not in str(error)


# ------------------------------------------------------- the block budget --


def budgeted_children(block_id: str, params: httpx.QueryParams) -> dict[str, Any]:
    """Three root blocks that all have children, and children that never end."""
    size = int(params["page_size"])
    if block_id == PAGE_ID:
        return {
            "results": [
                block_json("paragraph", block_id=f"root-{i}", text=f"root {i}", has_children=True)
                for i in range(3)
            ],
            "has_more": False,
            "next_cursor": None,
        }
    return {
        "results": [
            block_json("paragraph", block_id=f"{block_id}-{i}", text=f"child {i}")
            for i in range(size)
        ],
        "has_more": True,
        "next_cursor": "more",
    }


def test_the_block_budget_is_shared_across_the_depth_two_recursion() -> None:
    """400 blocks for the whole page, not 400 per level — and the reader is told
    the page continues."""
    fake = FakeNotion(page=page_json(), children=budgeted_children)
    result = get_page(fake)

    child_lines = [line for line in result.content.split("\n") if line.startswith("  child ")]
    assert len(child_lines) == MAX_BLOCKS_PER_PAGE - 1  # the root block itself cost one
    assert result.content.endswith(
        "(page truncated at 400 blocks — it continues beyond what is shown)"
    )

    requested = [
        (r.url.path.split("/")[3], r.url.params["page_size"]) for r in fake.paths("/v1/blocks")
    ]
    # The first root block drains what is left of the shared budget, so its two
    # siblings are never descended into at all.
    assert requested == [
        (PAGE_ID, "100"),
        ("root-0", "100"),
        ("root-0", "100"),
        ("root-0", "100"),
        ("root-0", "99"),
    ]


def test_the_recursion_stops_at_depth_two() -> None:
    def deep(block_id: str, _: httpx.QueryParams) -> dict[str, Any]:
        return {
            "results": [
                block_json("paragraph", block_id=f"{block_id}.1", text="text", has_children=True)
            ],
            "has_more": False,
            "next_cursor": None,
        }

    fake = FakeNotion(page=page_json(), children=deep)
    get_page(fake)
    assert [r.url.path.split("/")[3] for r in fake.paths("/v1/blocks")] == [PAGE_ID, f"{PAGE_ID}.1"]


# -------------------------------------------------------------- page ids --


@pytest.mark.parametrize(
    "raw_id",
    [
        "3c34fab12b9b80d68cfbc64d5b8cebe0",
        PAGE_ID,
        PAGE_ID.upper(),
        "https://www.notion.so/Atlas-Q2-Plan-3c34fab12b9b80d68cfbc64d5b8cebe0",
        "https://www.notion.so/Atlas-Q2-Plan-3c34fab12b9b80d68cfbc64d5b8cebe0?pvs=4",
        f"https://www.notion.so/workspace/{PAGE_ID}",
        f"  {PAGE_ID}  ",
    ],
)
def test_normalize_id_accepts_every_spelling_a_model_will_paste(raw_id: str) -> None:
    assert normalize_id(raw_id) == PAGE_ID


@pytest.mark.parametrize(
    "raw_id",
    ["", "Atlas Q2 Plan", "3c34fab1-2b9b", "3c34fab12b9b80d68cfbc64d5b8cebe", "zzzz-not-hex"],
)
def test_normalize_id_rejects_anything_else(raw_id: str) -> None:
    with pytest.raises(InvalidArgumentError):
        normalize_id(raw_id)
