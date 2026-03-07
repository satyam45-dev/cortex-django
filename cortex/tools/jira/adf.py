"""Atlassian Document Format conversion, both directions.

Reads need ADF to text: REST v3 returns descriptions and comment bodies as a
node tree, and handing that tree to the model would spend the token budget on
structural noise. Writes need text to ADF: the same v3 endpoints reject a plain
string for those fields. Both live here so the round trip is tested as one.
"""

from __future__ import annotations

from typing import Any


def adf_to_text(raw: Any) -> str:
    """Render an ADF document as plain text.

    Unknown node types are descended into rather than skipped: Atlassian adds
    types over time, and silently dropping a container loses real content — the
    failure that makes an agent confidently claim a ticket says nothing.
    """
    if isinstance(raw, str):
        # Some endpoints (and v2 responses) return a bare string where v3
        # returns a document. Accept both so a mixed response cannot fail.
        return raw.strip()
    if not isinstance(raw, dict):
        return ""

    blocks: list[str] = []
    for child in _children(raw):
        blocks.extend(_render_block(child, ""))
    return "\n".join(blocks).strip()


def text_to_adf(text: str) -> dict[str, Any]:
    """Build a minimal ADF document, one paragraph per non-empty line.

    The round trip is knowingly lossy: italics, strikethrough and nesting do not
    survive it, and blank lines are dropped because an empty paragraph is
    invalid ADF.
    """
    content: list[dict[str, Any]] = []
    for line in text.replace("\r\n", "\n").split("\n"):
        trimmed = line.strip()
        if trimmed:
            content.append({"type": "paragraph", "content": [{"type": "text", "text": trimmed}]})
    return {"type": "doc", "version": 1, "content": content}


def _render_block(node: dict[str, Any], prefix: str) -> list[str]:
    """One block-level node as zero or more lines, each carrying prefix (used
    for list markers and quote bars)."""
    node_type = _attr_of(node, "type")
    children = _children(node)

    if node_type == "paragraph":
        text = _render_inline(children)
        return _prefix_lines(text, prefix) if text.strip() else []

    if node_type == "heading":
        text = _render_inline(children)
        if not text.strip():
            return []
        # Markdown-style hashes: cheap, and the model reads them as structure.
        return _prefix_lines("#" * _heading_level(node) + " " + text, prefix)

    if node_type in ("bulletList", "orderedList"):
        return _render_list(node_type, children, prefix)

    if node_type == "listItem":
        return _render_blocks(children, prefix)

    if node_type == "blockquote":
        return _render_blocks(children, prefix + "> ")

    if node_type == "codeBlock":
        body = "".join(_attr_of(child, "text") for child in children).rstrip("\n")
        if not body:
            return []
        return [prefix + "```", *_prefix_lines(body, prefix), prefix + "```"]

    if node_type == "rule":
        return [prefix + "---"]

    if node_type == "table":
        return _render_table(children, prefix)

    if node_type in ("mediaSingle", "mediaGroup", "media"):
        # Attachments carry no text to reason over; name them so the model knows
        # something exists rather than seeing a gap.
        alt = _attr(node, "alt")
        return [prefix + (f"[attachment: {alt}]" if alt else "[attachment]")]

    if not node_type:
        return []

    # Unknown block: descend. If it turns out to be inline, the descent yields
    # nothing and the inline renderer below picks it up.
    lines = _render_blocks(children, prefix)
    if lines:
        return lines
    text = _render_inline([node])
    return _prefix_lines(text, prefix) if text.strip() else []


def _render_blocks(nodes: list[dict[str, Any]], prefix: str) -> list[str]:
    out: list[str] = []
    for node in nodes:
        out.extend(_render_block(node, prefix))
    return out


def _render_list(node_type: str, items: list[dict[str, Any]], prefix: str) -> list[str]:
    out: list[str] = []
    for index, item in enumerate(items):
        marker = f"{index + 1}. " if node_type == "orderedList" else "- "
        # The marker goes on the item's first line; continuation lines are
        # indented to match so nested content stays readable.
        for position, line in enumerate(_render_blocks(_children(item), "")):
            pad = marker if position == 0 else " " * len(marker)
            out.append(prefix + pad + line)
    return out


def _render_table(rows: list[dict[str, Any]], prefix: str) -> list[str]:
    out: list[str] = []
    for row in rows:
        cells = [" ".join(_render_blocks(_children(cell), "")) for cell in _children(row)]
        if cells:
            out.append(prefix + " | ".join(cells))
    return out


def _render_inline(nodes: list[dict[str, Any]]) -> str:
    """Inline nodes joined into one run of text."""
    parts: list[str] = []
    for node in nodes:
        node_type = _attr_of(node, "type")
        if node_type == "text":
            parts.append(_apply_marks(_attr_of(node, "text"), node.get("marks")))
        elif node_type == "hardBreak":
            parts.append("\n")
        elif node_type == "mention":
            # attrs.text is the display form, e.g. "@Priya Raman".
            text = _attr(node, "text")
            identifier = _attr(node, "id")
            parts.append(text or (f"@{identifier}" if identifier else ""))
        elif node_type == "emoji":
            parts.append(_attr(node, "text") or _attr(node, "shortName"))
        elif node_type == "date":
            parts.append(_attr(node, "timestamp"))
        elif node_type == "status":
            text = _attr(node, "text")
            parts.append(f"[{text}]" if text else "")
        elif node_type in ("inlineCard", "blockCard", "embedCard"):
            parts.append(_attr(node, "url"))
        else:
            # Unknown inline node: recurse so nested text survives.
            parts.append(_render_inline(_children(node)))
    return "".join(parts)


def _apply_marks(text: str, marks: Any) -> str:
    """Only `link` is materialised — bold and italic carry no meaning for a model
    reading plain text, and the markup would only cost tokens."""
    if not isinstance(marks, list):
        return text
    for mark in marks:
        if not isinstance(mark, dict) or _attr_of(mark, "type") != "link":
            continue
        href = _attr(mark, "href")
        if href and href != text:
            return f"{text} ({href})"
    return text


def _heading_level(node: dict[str, Any]) -> int:
    raw = node.get("attrs", {}).get("level") if isinstance(node.get("attrs"), dict) else None
    if isinstance(raw, int) and not isinstance(raw, bool) and 1 <= raw <= 6:
        return raw
    return 1


def _prefix_lines(text: str, prefix: str) -> list[str]:
    return [prefix + line for line in text.split("\n")]


def _children(node: dict[str, Any]) -> list[dict[str, Any]]:
    content = node.get("content")
    if not isinstance(content, list):
        return []
    return [child for child in content if isinstance(child, dict)]


def _attr_of(node: dict[str, Any], key: str) -> str:
    value = node.get(key)
    return value if isinstance(value, str) else ""


def _attr(node: dict[str, Any], key: str) -> str:
    """A string attribute, tolerating a missing or non-string one."""
    attrs = node.get("attrs")
    if not isinstance(attrs, dict):
        return ""
    value = attrs.get(key)
    return value if isinstance(value, str) else ""
