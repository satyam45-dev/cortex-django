"""Notion blocks to markdown: every supported type, the numbered-list counter,
nesting, and the marker that keeps an unknown block from vanishing."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from cortex.tools.notion.blocks import (
    Block,
    RichText,
    block_from_json,
    blocks_to_markdown,
    collapse_blank_lines,
    render_rich_text,
)


def span(text: str, *, href: str = "", **marks: bool) -> dict[str, Any]:
    return {"type": "text", "plain_text": text, "href": href, "annotations": dict(marks)}


def raw(block_type: str, *, block_id: str = "blk", text: str | None = None, **payload: Any) -> dict:
    if text is not None:
        payload["rich_text"] = [span(text)]
    return {
        "object": "block",
        "id": block_id,
        "type": block_type,
        "has_children": False,
        block_type: payload,
    }


def parsed(source: dict[str, Any], children: Sequence[dict[str, Any]] = ()) -> Block:
    block = block_from_json(source)
    block.children = [block_from_json(child) for child in children]
    return block


def render(*sources: dict[str, Any]) -> str:
    return blocks_to_markdown([block_from_json(source) for source in sources])


# ------------------------------------------------------------ block types --


def test_every_supported_block_type_renders_its_markdown() -> None:
    markdown = render(
        raw("paragraph", text="The vendor was chosen in April."),
        raw("heading_1", text="Plan"),
        raw("heading_2", text="Scope"),
        raw("heading_3", text="Risks"),
        raw("bulleted_list_item", text="Ship the migration"),
        raw("toggle", text="Details"),
        raw("numbered_list_item", text="Sign the contract"),
        raw("numbered_list_item", text="Start the pilot"),
        raw("to_do", text="Draft the brief", checked=False),
        raw("to_do", text="Book the review", checked=True),
        raw("quote", text="We are two weeks late."),
        raw("callout", text="Owner: Priya Raman"),
        raw("code", text="print(1)", language="python"),
        raw("divider"),
        raw("child_page", block_id="9f2c", title="Vendor comparison"),
    )

    assert markdown == "\n".join(
        [
            "The vendor was chosen in April.",
            "# Plan",
            "## Scope",
            "### Risks",
            "- Ship the migration",
            "- Details",
            "1. Sign the contract",
            "2. Start the pilot",
            "- [ ] Draft the brief",
            "- [x] Book the review",
            "> We are two weeks late.",
            "> Owner: Priya Raman",
            "```python",
            "print(1)",
            "```",
            "---",
            "- [sub-page] Vendor comparison (id: 9f2c)",
        ]
    )


def test_an_unknown_type_renders_a_visible_marker_rather_than_nothing() -> None:
    """A dropped block is how an agent concludes a document says nothing about
    the thing it says."""
    assert render(raw("synced_block"), raw("paragraph", text="after")) == (
        "[unsupported block: synced_block]\nafter"
    )


def test_an_empty_paragraph_is_dropped_and_blank_runs_collapse() -> None:
    markdown = render(
        raw("paragraph", text="first"),
        raw("paragraph", text="   "),
        raw("paragraph", text="second"),
    )
    assert markdown == "first\nsecond"
    assert collapse_blank_lines("a\n\n\n\nb") == "a\n\nb"


# ----------------------------------------------------------- numbering --


def test_the_numbered_counter_resets_after_a_non_numbered_sibling() -> None:
    """Two lists in one document each start at 1 rather than the second
    continuing the first."""
    markdown = blocks_to_markdown(
        [
            block_from_json(raw("numbered_list_item", text="one")),
            block_from_json(raw("numbered_list_item", text="two")),
            block_from_json(raw("paragraph", text="An aside.")),
            block_from_json(raw("numbered_list_item", text="one again")),
            block_from_json(raw("numbered_list_item", text="two again")),
        ]
    )
    assert markdown == "\n".join(["1. one", "2. two", "An aside.", "1. one again", "2. two again"])


# -------------------------------------------------------------- nesting --


def test_children_are_indented_two_spaces_under_their_parent() -> None:
    markdown = blocks_to_markdown(
        [
            parsed(
                raw("bulleted_list_item", text="Blockers"),
                [raw("bulleted_list_item", text="Waiting on legal"), raw("divider")],
            )
        ]
    )
    assert markdown == "- Blockers\n  - Waiting on legal\n  ---"


def test_a_child_list_numbers_independently_of_its_parent() -> None:
    markdown = blocks_to_markdown(
        [
            parsed(
                raw("numbered_list_item", text="Phase one"),
                [raw("numbered_list_item", text="Kick-off")],
            ),
            block_from_json(raw("numbered_list_item", text="Phase two")),
        ]
    )
    assert markdown == "1. Phase one\n  1. Kick-off\n2. Phase two"


def test_a_multi_line_paragraph_keeps_the_indent_on_every_line() -> None:
    markdown = blocks_to_markdown(
        [parsed(raw("toggle", text="Notes"), [raw("paragraph", text="line one\nline two")])]
    )
    assert markdown == "- Notes\n  line one\n  line two"


# ------------------------------------------------------------ rich text --


def spans(*sources: dict) -> list[RichText]:
    return [RichText.from_json(source) for source in sources]


def test_annotations_and_links_survive_as_markdown() -> None:
    rendered = render_rich_text(
        spans(
            span("We picked "),
            span("Northwind", bold=True),
            span(" over "),
            span("Acme", strikethrough=True),
            span(" — see ", italic=True),
            span("the brief", href="https://example.test/brief"),
            span(" and "),
            span("ATLAS-145", code=True),
        )
    )
    assert rendered == (
        "We picked **Northwind** over ~~Acme~~ *— see* "
        "[the brief](https://example.test/brief) and `ATLAS-145`"
    )


def test_whitespace_moves_outside_the_markers() -> None:
    """Notion routinely produces trailing spaces inside an annotated span, and
    `**bold **text` renders wrong in every implementation."""
    assert render_rich_text(spans(span("  bold  ", bold=True), span("text"))) == "  **bold**  text"


def test_a_whitespace_only_span_is_kept_verbatim() -> None:
    assert render_rich_text(spans(span("a"), span("   ", bold=True), span("b"))) == "a   b"


def test_stacked_annotations_nest_from_the_inside_out() -> None:
    assert render_rich_text(spans(span("x", bold=True, italic=True, code=True))) == "***`x`***"
