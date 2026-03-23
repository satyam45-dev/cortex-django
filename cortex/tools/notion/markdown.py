"""Markdown to Notion blocks — the inverse of `cortex.tools.notion.blocks`.

The subset is deliberately small: headings, bullets, numbered items, to-dos,
quotes, code fences, dividers, paragraphs, and inline bold, code and links.
Anything else arrives as literal text rather than silently vanishing.

The round trip is knowingly lossy: `blocks_to_markdown` emits *italic* and
~~strike~~, which the inline parser here does not read back, and its two-space
child indentation flattens. Nesting therefore does not survive a round trip.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

# Notion's limits on children per request and characters per text span.
MAX_BLOCKS_PER_APPEND = 100
MAX_RICH_TEXT_CHARS = 2000

BlockPayload = dict[str, Any]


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
