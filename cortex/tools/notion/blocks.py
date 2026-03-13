"""Notion blocks rendered to markdown.

Notion returns a page as block objects whose payload hides under a key named
for the block's own type, and handing that JSON to the model would spend the
token budget on structure. An unrecognised type renders as a visible marker
rather than nothing: silently dropped content is how an agent ends up reporting
that a document says nothing about the thing it says.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

INDENT = "  "


def as_text(value: object) -> str:
    """Coerce a JSON value to a string, treating any other type as absent."""
    return value if isinstance(value, str) else ""


@dataclass(frozen=True)
class RichText:
    """One span of Notion rich text.

    `plain_text` is the flattened content Notion computes, so mentions of people
    and dates arrive already rendered and need no modelling of their own.
    """

    plain_text: str = ""
    href: str = ""
    bold: bool = False
    italic: bool = False
    strikethrough: bool = False
    code: bool = False

    @classmethod
    def from_json(cls, raw: Mapping[str, Any]) -> RichText:
        annotations = raw.get("annotations")
        marks = annotations if isinstance(annotations, Mapping) else {}
        return cls(
            plain_text=as_text(raw.get("plain_text")),
            href=as_text(raw.get("href")),
            bold=bool(marks.get("bold")),
            italic=bool(marks.get("italic")),
            strikethrough=bool(marks.get("strikethrough")),
            code=bool(marks.get("code")),
        )


@dataclass
class Block:
    """One Notion block, with its type-named payload lifted into flat fields."""

    id: str = ""
    type: str = ""
    has_children: bool = False
    rich_text: tuple[RichText, ...] = ()
    # Set on to_do, code and child_page blocks respectively.
    checked: bool = False
    language: str = ""
    title: str = ""
    children: list[Block] = field(default_factory=list)


def block_from_json(raw: Mapping[str, Any]) -> Block:
    """Decode a block, lifting `.<type>.rich_text` and friends into one shape."""
    block_type = as_text(raw.get("type"))
    payload = raw.get(block_type)
    content: Mapping[str, Any] = payload if isinstance(payload, Mapping) else {}
    spans = content.get("rich_text")
    return Block(
        id=as_text(raw.get("id")),
        type=block_type,
        has_children=bool(raw.get("has_children")),
        rich_text=tuple(
            RichText.from_json(span)
            for span in (spans if isinstance(spans, list) else [])
            if isinstance(span, Mapping)
        ),
        checked=bool(content.get("checked")),
        language=as_text(content.get("language")),
        title=as_text(content.get("title")),
    )


def flatten_plain(spans: Sequence[RichText]) -> str:
    """Concatenate rich text without formatting, for titles."""
    return "".join(span.plain_text for span in spans).strip()


def blocks_to_markdown(blocks: Sequence[Block]) -> str:
    """Render a block tree as markdown, children indented under their parent."""
    lines: list[str] = []
    _render_blocks(lines, blocks, "")
    return collapse_blank_lines("\n".join(lines)).strip()


def _render_blocks(out: list[str], blocks: Sequence[Block], indent: str) -> None:
    """Render a sibling list. The number resets on any non-numbered block, so
    two lists in one document each start at 1."""
    number = 0
    for block in blocks:
        number = number + 1 if block.type == "numbered_list_item" else 0
        _render_block(out, block, indent, number)


def _render_block(out: list[str], block: Block, indent: str, number: int) -> None:
    text = render_rich_text(block.rich_text)

    if block.type == "paragraph":
        if text.strip():
            _write(out, indent, text)
    elif block.type in {"heading_1", "heading_2", "heading_3"}:
        _write(out, indent, "#" * int(block.type[-1]) + " " + text)
    elif block.type in {"bulleted_list_item", "toggle"}:
        _write(out, indent, "- " + text)
    elif block.type == "numbered_list_item":
        _write(out, indent, f"{max(number, 1)}. {text}")
    elif block.type == "to_do":
        _write(out, indent, f"- [{'x' if block.checked else ' '}] {text}")
    elif block.type in {"quote", "callout"}:
        # A callout is a paragraph in a coloured box, and the box is not a fact.
        _write(out, indent, "> " + text)
    elif block.type == "code":
        _write(out, indent, "```" + block.language)
        _write(out, indent, text)
        _write(out, indent, "```")
    elif block.type == "divider":
        _write(out, indent, "---")
    elif block.type == "child_page":
        # The id is what the agent needs to call notion_get_page on the sub-page.
        _write(out, indent, f"- [sub-page] {block.title} (id: {block.id})")
    else:
        _write(out, indent, f"[unsupported block: {block.type}]")

    if block.children:
        _render_blocks(out, block.children, indent + INDENT)


def _write(out: list[str], indent: str, text: str) -> None:
    """Apply the indent to every line, so a multi-line paragraph nested under a
    bullet stays nested."""
    out.extend(indent + line for line in text.split("\n"))


def render_rich_text(spans: Sequence[RichText]) -> str:
    """Render a rich-text run, keeping the annotations that carry meaning.

    Whitespace moves outside the markers: Notion routinely produces trailing
    spaces inside an annotated span, and `**bold **text` renders wrong.
    """
    out: list[str] = []
    for span in spans:
        text = span.plain_text
        if not text:
            continue
        core = text.strip()
        if not core:
            out.append(text)
            continue

        leading = text[: len(text) - len(text.lstrip(" \t"))]
        trailing = text[len(text.rstrip(" \t")) :]
        if span.code:
            core = f"`{core}`"
        if span.bold:
            core = f"**{core}**"
        if span.italic:
            core = f"*{core}*"
        if span.strikethrough:
            core = f"~~{core}~~"
        if span.href:
            core = f"[{core}]({span.href})"
        out.append(leading + core + trailing)
    return "".join(out)


def collapse_blank_lines(text: str) -> str:
    """Squeeze runs of blank lines to one — Notion pages are full of empty
    paragraphs used as spacing, and each is a token paid for every iteration."""
    out: list[str] = []
    blank = False
    for line in text.split("\n"):
        if not line.strip():
            if blank:
                continue
            blank = True
        else:
            blank = False
        out.append(line.rstrip(" \t"))
    return "\n".join(out)
