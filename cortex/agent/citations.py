"""The citation pass.

The loop produces prose. This turns it into prose whose claims are individually
traceable: a second, structured call re-reads the answer against the numbered
list of everything the run actually fetched and returns the same answer with
inline `[n]` markers plus a marker→evidence mapping.

Two design points, both easy to get wrong:

* **The model never sees an evidence UUID.** It cites by the sequence number it
  was shown (`evidence.seq`). Handing a model opaque identifiers and asking it to
  copy them back is how you get citations that point at nothing.
* **The pass cannot fail the run.** By the time it runs the investigation has
  made a dozen paid calls and produced a usable answer; losing that because a
  citation call timed out would be a spectacularly bad trade. Every failure path
  stores the uncited draft and records why.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC
from typing import Any
from uuid import UUID

from cortex.llm import Schema
from cortex.models import Evidence

# Caps the LISTED evidence only: the rows all remain in the database and in the
# trace, they simply cannot be cited. Ordering is by seq, so what survives is
# what the run found first — which is what its narrative is built on.
MAX_EVIDENCE_IN_PROMPT = 40

SKIPPED_LOAD_FAILED = "evidence could not be loaded"
SKIPPED_NO_EVIDENCE = "the run gathered no evidence"
SKIPPED_CALL_FAILED = "the citation call failed"
SKIPPED_UNPARSEABLE = "the citation call returned unparseable output"
SKIPPED_EMPTY_ANSWER = "the citation call returned an empty answer"

# Strict mode admits no optional fields — every property is required and every
# object closed — so an empty claim is expressible and an absent one is not.
CITATION_SCHEMA = Schema(
    name="cited_answer",
    description="The final answer with inline [n] markers and the evidence each marker cites.",
    definition={
        "type": "object",
        "additionalProperties": False,
        "required": ["answer_markdown", "citations"],
        "properties": {
            "answer_markdown": {
                "type": "string",
                "description": (
                    "The answer in Markdown, with inline [n] markers placed immediately "
                    "after the claims they support."
                ),
            },
            "citations": {
                "type": "array",
                "description": "One entry per distinct [n] marker used in answer_markdown.",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["marker", "evidence_id", "claim"],
                    "properties": {
                        "marker": {
                            "type": "string",
                            "description": (
                                'The marker exactly as it appears in answer_markdown, e.g. "[2]".'
                            ),
                        },
                        "evidence_id": {
                            "type": "integer",
                            "description": (
                                "The number of the evidence item from the EVIDENCE list "
                                "that supports this claim."
                            ),
                        },
                        "claim": {
                            "type": "string",
                            "description": (
                                "The specific sentence or clause in the answer that this "
                                "evidence supports."
                            ),
                        },
                    },
                },
            },
        },
    },
)


@dataclass(frozen=True)
class DraftCitation:
    """One model-proposed citation. `evidence_id` is the number from the prompt's
    evidence list, not a database id, and is untyped until validated."""

    marker: str
    evidence_id: Any
    claim: str = ""


@dataclass(frozen=True)
class CitationDraft:
    """What the model returns."""

    answer_markdown: str = ""
    citations: list[DraftCitation] = field(default_factory=list)


@dataclass(frozen=True)
class ResolvedCitation:
    """A citation that survived validation, renumbered."""

    marker: str
    evidence_seq: int
    claim: str = ""


@dataclass(frozen=True)
class Citation:
    """A resolved citation bound to its database row, ready to persist."""

    marker: str
    evidence_id: UUID
    evidence_seq: int
    claim: str = ""


@dataclass
class CitationOutcome:
    """What the citation pass hands to the terminal write-back."""

    # Rewritten when the pass ran; the untouched draft when it did not.
    answer: str
    citations: list[Citation] = field(default_factory=list)
    dropped: int = 0
    # How many items the pass was offered — the denominator that makes
    # `dropped` readable.
    evidence_count: int = 0
    # Empty when the pass ran normally.
    skipped: str = ""


MARKER_PATTERN = re.compile(r"\[(\d+)\]")

# Both require a non-space character immediately before the run they collapse,
# which confines them to gaps left mid-line and keeps them away from leading
# indentation — a rule collapsing spaces anywhere would re-indent a nested list
# item and turn a four-space code block into a paragraph. Trailing whitespace is
# left alone for the same reason: two spaces at end of line is a hard break.
SPACE_BEFORE_PUNCTUATION = re.compile(r"(\S)[ \t]+([.,;:!?)\]])")
REPEATED_SPACE = re.compile(r"(\S)[ \t]{2,}")


def marker_number(marker: str) -> int | None:
    """Extract the digits from a marker, accepting both "[3]" and "3" because
    models write it both ways."""
    trimmed = marker.strip().removeprefix("[").removesuffix("]").strip()
    try:
        number = int(trimmed)
    except ValueError:
        return None
    return number if number >= 1 else None


def tidy_after_removal(answer: str) -> str:
    """Repair the whitespace a deleted marker leaves behind — "the answer [4]."
    becoming "the answer ." is the artefact being fixed."""
    answer = SPACE_BEFORE_PUNCTUATION.sub(r"\1\2", answer)
    return REPEATED_SPACE.sub(r"\1 ", answer)


def parse_citation_draft(raw: str) -> CitationDraft:
    """Decode the structured response. Raises `ValueError` on anything that is
    not the documented shape, which the caller degrades on."""
    decoded = json.loads(raw)
    if not isinstance(decoded, dict):
        raise ValueError("citation response is not a JSON object")
    answer = decoded.get("answer_markdown", "")
    if not isinstance(answer, str):
        raise ValueError("answer_markdown is not a string")

    entries = decoded.get("citations", [])
    if entries is None:
        entries = []
    if not isinstance(entries, list):
        raise ValueError("citations is not an array")

    citations: list[DraftCitation] = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("a citation entry is not an object")
        claim = entry.get("claim", "")
        citations.append(
            DraftCitation(
                marker=str(entry.get("marker", "")),
                evidence_id=entry.get("evidence_id"),
                claim=claim if isinstance(claim, str) else "",
            )
        )
    return CitationDraft(answer_markdown=answer, citations=citations)


def apply_citations(
    draft: CitationDraft, evidence_count: int
) -> tuple[str, list[ResolvedCitation], int]:
    """Validate and renumber a model-produced citation draft.

    A pure function over the model's output — no database, no clock — which is
    what makes the hallucinated-citation guard testable in isolation. Three
    things happen, in this order:

    1. A citation whose `evidence_id` is not an integer in `1..evidence_count` is
       dropped. **This is the guard**: the model is perfectly capable of citing
       evidence [9] in a run that gathered four items. A repeated marker is a
       contradiction — one marker cannot cite two things — so the first wins and
       the duplicate counts as dropped.
    2. Markers are scanned in order of appearance. One backed by a surviving
       citation is renumbered to the next free number from 1; one backed by
       nothing is deleted from the text. Renumbering is what makes the answer
       read [1][2][3] and guarantees markers and citation list agree.
    3. A citation the model listed but never placed is dropped: it cannot be
       rendered, so it would put a row in the trace no part of the answer
       points at.
    """
    dropped = 0
    by_marker: dict[int, DraftCitation] = {}
    for candidate in draft.citations:
        number = marker_number(candidate.marker)
        if number is None or not _in_range(candidate.evidence_id, evidence_count):
            dropped += 1
            continue
        if number in by_marker:
            dropped += 1
            continue
        by_marker[number] = candidate

    resolved: list[ResolvedCitation] = []
    assigned: dict[int, int] = {}
    removed = False

    def rewrite(match: re.Match[str]) -> str:
        nonlocal removed
        number = marker_number(match.group(0))
        if number is None:
            return match.group(0)
        if number in assigned:
            return f"[{assigned[number]}]"
        source = by_marker.get(number)
        if source is None:
            removed = True
            return ""
        renumbered = len(resolved) + 1
        assigned[number] = renumbered
        resolved.append(
            ResolvedCitation(
                marker=f"[{renumbered}]",
                evidence_seq=int(source.evidence_id),
                claim=source.claim,
            )
        )
        return f"[{renumbered}]"

    answer = MARKER_PATTERN.sub(rewrite, draft.answer_markdown)
    # Citations the model listed but never placed in the text.
    dropped += len(by_marker) - len(assigned)

    if removed:
        answer = tidy_after_removal(answer)
    return answer, resolved, dropped


def _in_range(value: Any, evidence_count: int) -> bool:
    """`bool` is an `int` in Python, and `True` is not a citation number."""
    if not isinstance(value, int) or isinstance(value, bool):
        return False
    return 1 <= value <= evidence_count


def render_evidence(rows: Sequence[Evidence]) -> str:
    """Format the numbered list the model cites against.

    The number leading each line is `evidence.seq` and is the only handle the
    model is given; everything else exists so it can tell items apart.
    """
    lines: list[str] = []
    for row in rows:
        line = f"[{row.seq}] {row.source} {row.external_id}"
        if row.title:
            line += f" — {row.title}"
        if row.source_timestamp is not None:
            line += f" ({row.source_timestamp.astimezone(UTC).strftime('%Y-%m-%d')})"
        lines.append(line)
        if row.snippet:
            lines.append(f"    {row.snippet}")
    return "\n".join(lines) + ("\n" if lines else "")
