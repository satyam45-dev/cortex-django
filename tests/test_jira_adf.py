"""ADF conversion in both directions.

The unknown-node case is the one that matters: Atlassian adds node types over
time, and a renderer that drops what it does not recognize is how an agent ends
up confidently reporting that a ticket says nothing.
"""

from __future__ import annotations

from typing import Any

from cortex.tools.jira.adf import adf_to_text, text_to_adf


def doc(*content: dict[str, Any]) -> dict[str, Any]:
    return {"type": "doc", "version": 1, "content": list(content)}


def para(*content: dict[str, Any]) -> dict[str, Any]:
    return {"type": "paragraph", "content": list(content)}


def text(value: str, marks: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    node: dict[str, Any] = {"type": "text", "text": value}
    if marks:
        node["marks"] = marks
    return node


def item(*content: dict[str, Any]) -> dict[str, Any]:
    return {"type": "listItem", "content": list(content)}


# ------------------------------------------------------------ adf_to_text --


def test_a_bare_json_string_is_returned_trimmed() -> None:
    assert adf_to_text("  plain v2 description  ") == "plain v2 description"


def test_absent_and_non_document_values_render_empty() -> None:
    assert adf_to_text(None) == ""
    assert adf_to_text([]) == ""
    assert adf_to_text({}) == ""


def test_paragraphs_render_one_per_line_and_empty_ones_are_dropped() -> None:
    rendered = adf_to_text(doc(para(text("first")), para(), para(text("second"))))
    assert rendered == "first\nsecond"


def test_a_heading_renders_as_markdown_hashes_at_its_level() -> None:
    heading = {"type": "heading", "attrs": {"level": 3}, "content": [text("Root cause")]}
    assert adf_to_text(doc(heading)) == "### Root cause"


def test_a_heading_without_a_usable_level_falls_back_to_one_hash() -> None:
    for level in (None, 0, 9, "2"):
        heading: dict[str, Any] = {"type": "heading", "content": [text("Title")]}
        if level is not None:
            heading["attrs"] = {"level": level}
        assert adf_to_text(doc(heading)) == "# Title"


def test_a_bullet_list_marks_the_first_line_and_indents_continuations() -> None:
    listing = {
        "type": "bulletList",
        "content": [
            item(para(text("vendor sandbox down")), para(text("since Tuesday"))),
            item(para(text("waiting on legal"))),
        ],
    }
    assert adf_to_text(doc(listing)) == (
        "- vendor sandbox down\n  since Tuesday\n- waiting on legal"
    )


def test_an_ordered_list_numbers_its_items() -> None:
    listing = {
        "type": "orderedList",
        "content": [item(para(text("reproduce"))), item(para(text("patch")))],
    }
    assert adf_to_text(doc(listing)) == "1. reproduce\n2. patch"


def test_a_blockquote_prefixes_every_line() -> None:
    quote = {"type": "blockquote", "content": [para(text("they said no")), para(text("twice"))]}
    assert adf_to_text(doc(quote)) == "> they said no\n> twice"


def test_a_code_block_is_fenced_and_an_empty_one_is_dropped() -> None:
    code = {"type": "codeBlock", "content": [text("go build ./...\nexit 1\n")]}
    assert adf_to_text(doc(code)) == "```\ngo build ./...\nexit 1\n```"
    assert adf_to_text(doc({"type": "codeBlock", "content": []})) == ""


def test_a_rule_renders_as_three_dashes() -> None:
    assert adf_to_text(doc({"type": "rule"})) == "---"


def test_a_table_renders_one_line_per_row_with_piped_cells() -> None:
    def cell(value: str) -> dict[str, Any]:
        return {"type": "tableCell", "content": [para(text(value))]}

    table = {
        "type": "table",
        "content": [
            {"type": "tableRow", "content": [cell("env"), cell("status")]},
            {"type": "tableRow", "content": [cell("staging"), cell("green")]},
        ],
    }
    assert adf_to_text(doc(table)) == "env | status\nstaging | green"


def test_media_is_named_so_the_model_knows_something_exists() -> None:
    assert adf_to_text(doc({"type": "media", "attrs": {"alt": "trace.png"}})) == (
        "[attachment: trace.png]"
    )
    assert adf_to_text(doc({"type": "mediaSingle"})) == "[attachment]"


def test_only_the_link_mark_is_materialised() -> None:
    marked = para(
        text("the runbook", [{"type": "link", "attrs": {"href": "https://wiki.test/runbook"}}]),
        text(" is "),
        text("bold", [{"type": "strong"}]),
        text(" and "),
        text("italic", [{"type": "em"}]),
    )
    assert adf_to_text(doc(marked)) == (
        "the runbook (https://wiki.test/runbook) is bold and italic"
    )


def test_a_link_whose_href_equals_its_text_is_not_doubled() -> None:
    href = "https://wiki.test/runbook"
    marked = para(text(href, [{"type": "link", "attrs": {"href": href}}]))
    assert adf_to_text(doc(marked)) == href


def test_inline_nodes_render_their_display_forms() -> None:
    inline = para(
        {"type": "mention", "attrs": {"text": "@Priya Raman"}},
        text(" and "),
        {"type": "mention", "attrs": {"id": "557058:abc"}},
        text(" "),
        {"type": "emoji", "attrs": {"text": "🔥", "shortName": ":fire:"}},
        text(" "),
        {"type": "date", "attrs": {"timestamp": "2026-06-15"}},
        text(" "),
        {"type": "status", "attrs": {"text": "BLOCKED"}},
        text(" "),
        {"type": "inlineCard", "attrs": {"url": "https://jira.test/browse/ATLAS-1"}},
    )
    assert adf_to_text(doc(inline)) == (
        "@Priya Raman and @557058:abc 🔥 2026-06-15 [BLOCKED] https://jira.test/browse/ATLAS-1"
    )


def test_an_emoji_without_text_falls_back_to_its_short_name() -> None:
    assert adf_to_text(doc(para({"type": "emoji", "attrs": {"shortName": ":fire:"}}))) == ":fire:"


def test_a_hard_break_becomes_a_newline() -> None:
    broken = para(text("line one"), {"type": "hardBreak"}, text("line two"))
    assert adf_to_text(doc(broken)) == "line one\nline two"


def test_an_unknown_block_node_is_descended_into_rather_than_dropped() -> None:
    unknown = {
        "type": "expand",
        "attrs": {"title": "Details"},
        "content": [para(text("the vendor sandbox is down"))],
    }
    assert adf_to_text(doc(unknown)) == "the vendor sandbox is down"


def test_an_unknown_inline_node_falls_through_to_the_inline_renderer() -> None:
    # No block children to descend into, so the block path yields nothing and
    # the inline path has to pick the nested text up.
    unknown = {"type": "someFutureInline", "content": [text("still readable")]}
    assert adf_to_text(doc(unknown)) == "still readable"


def test_an_unknown_node_with_nothing_to_render_is_skipped() -> None:
    assert adf_to_text(doc({"type": "futureThing"}, para(text("kept")))) == "kept"


def test_a_full_document_renders_in_order() -> None:
    rendered = adf_to_text(
        doc(
            {"type": "heading", "attrs": {"level": 2}, "content": [text("Status")]},
            para(text("Blocked on the vendor.")),
            {"type": "bulletList", "content": [item(para(text("sandbox down")))]},
            {"type": "rule"},
            {"type": "codeBlock", "content": [text("curl -v https://vendor.test")]},
        )
    )
    assert rendered == (
        "## Status\n"
        "Blocked on the vendor.\n"
        "- sandbox down\n"
        "---\n"
        "```\ncurl -v https://vendor.test\n```"
    )


# ------------------------------------------------------------ text_to_adf --


def test_text_to_adf_builds_one_paragraph_per_line() -> None:
    assert text_to_adf("first\nsecond") == {
        "type": "doc",
        "version": 1,
        "content": [para(text("first")), para(text("second"))],
    }


def test_text_to_adf_drops_blank_lines_because_an_empty_paragraph_is_invalid() -> None:
    built = text_to_adf("first\r\n\r\n   \r\nsecond")
    assert [node["content"][0]["text"] for node in built["content"]] == ["first", "second"]


def test_text_to_adf_of_nothing_is_a_valid_empty_document() -> None:
    assert text_to_adf("   \n\n") == {"type": "doc", "version": 1, "content": []}


def test_plain_paragraphs_round_trip() -> None:
    original = "The vendor sandbox is down.\nEscalated to legal on Tuesday."
    assert adf_to_text(text_to_adf(original)) == original


def test_the_round_trip_is_lossy_for_formatting_by_design() -> None:
    # Marks are not reconstructed: the text survives, the emphasis does not.
    once = adf_to_text(doc(para(text("shipped", [{"type": "strong"}]))))
    assert adf_to_text(text_to_adf(once)) == "shipped"
