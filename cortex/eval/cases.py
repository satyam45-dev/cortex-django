"""Loading and validating the graded cases.

One case per YAML file in `evals/cases/`, read in sorted order so case order is
stable across runs. Validation is strict on purpose: a typoed field name would
otherwise become a default, and a case with a misspelled `max_tool_calls` would
grade efficiency against zero forever.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

# A case's category decides how it is judged — a negative case passes
# correctness by honestly declining — and which column of the summary it lands in.
CATEGORY_SINGLE_HOP = "single-hop"
CATEGORY_MULTI_HOP = "multi-hop"
CATEGORY_CROSS_SOURCE = "cross-source"
CATEGORY_NEGATIVE = "negative"

CATEGORIES = (
    CATEGORY_SINGLE_HOP,
    CATEGORY_MULTI_HOP,
    CATEGORY_CROSS_SOURCE,
    CATEGORY_NEGATIVE,
)

FIELDS = frozenset(
    {"id", "question", "expected_answer", "expected_sources", "category", "max_tool_calls"}
)


class CaseError(Exception):
    """A case file is missing, malformed, or contradicts itself."""


@dataclass(frozen=True)
class Case:
    """One graded question."""

    id: str
    question: str
    # What the correctness judge grades against. For a negative case it
    # describes the honest decline.
    expected_answer: str
    category: str
    # The efficiency budget: the run passes when it used at most this many
    # tool calls.
    max_tool_calls: int
    # Matched case-insensitively as substrings of an evidence row's
    # external_id, title or url: Jira keys are assigned at seed time and
    # Gmail/Notion ids are opaque, so case authors write issue summaries, page
    # titles and mail subjects instead.
    expected_sources: tuple[str, ...] = field(default_factory=tuple)


def load_cases(directory: Path) -> list[Case]:
    """Every `*.yaml` in `directory`, validated as a set."""
    if not directory.is_dir():
        raise CaseError(f"no cases directory at {directory}")

    names = sorted(
        entry.name
        for entry in directory.iterdir()
        if entry.is_file() and not entry.name.startswith(".")
    )
    for name in names:
        # Anything else in the directory is an error rather than silently
        # skipped: a case saved as .txt would drop out of the suite unnoticed,
        # and the printed case count is the only thing that would show it.
        if not name.endswith((".yaml", ".yml")):
            raise CaseError(f"unexpected file {name} in cases directory: cases must be *.yaml")
    if not names:
        raise CaseError(f"no *.yaml cases in {directory}")

    cases: list[Case] = []
    seen: dict[str, str] = {}
    for name in names:
        case = parse_case((directory / name).read_text(), name)
        if case.id in seen:
            raise CaseError(f"case {name}: id {case.id!r} already used by {seen[case.id]}")
        seen[case.id] = name
        cases.append(case)
    return cases


def parse_case(raw: str, name: str = "<case>") -> Case:
    """Decode and validate one case document."""
    try:
        decoded = yaml.safe_load(raw)
    except yaml.YAMLError as exc:
        raise CaseError(f"parse case {name}: {exc}") from exc
    if not isinstance(decoded, dict):
        raise CaseError(f"case {name}: the document is not a mapping")

    unknown = sorted(set(decoded) - FIELDS)
    if unknown:
        raise CaseError(f"case {name}: unknown field(s) {', '.join(unknown)}")

    case = Case(
        id=_text(decoded, "id"),
        question=_text(decoded, "question"),
        expected_answer=_text(decoded, "expected_answer"),
        category=_text(decoded, "category"),
        max_tool_calls=_int(decoded, "max_tool_calls", name),
        expected_sources=_sources(decoded, name),
    )
    _validate(case, name)
    return case


def _validate(case: Case, name: str) -> None:
    """The invariants grading depends on."""
    for attribute in ("id", "question", "expected_answer"):
        if not getattr(case, attribute):
            raise CaseError(f"case {name}: {attribute} is required")
    if case.category not in CATEGORIES:
        raise CaseError(
            f"case {name}: category {case.category!r} is not one of {', '.join(CATEGORIES)}"
        )
    if case.max_tool_calls <= 0:
        raise CaseError(f"case {name}: max_tool_calls must be positive")
    if case.category == CATEGORY_NEGATIVE and case.expected_sources:
        # A negative case asks about something absent from the data; expecting
        # sources for it is a contradiction that makes overlap unpassable.
        raise CaseError(f"case {name}: negative cases must not list expected_sources")
    if case.category != CATEGORY_NEGATIVE and not case.expected_sources:
        raise CaseError(f"case {name}: non-negative cases must list at least one expected source")


def _text(decoded: dict[str, Any], key: str) -> str:
    value = decoded.get(key)
    return value.strip() if isinstance(value, str) else ""


def _int(decoded: dict[str, Any], key: str, name: str) -> int:
    value = decoded.get(key)
    if value is None:
        raise CaseError(f"case {name}: {key} is required")
    if not isinstance(value, int) or isinstance(value, bool):
        raise CaseError(f"case {name}: {key} must be an integer")
    return value


def _sources(decoded: dict[str, Any], name: str) -> tuple[str, ...]:
    value = decoded.get("expected_sources")
    if value is None:
        return ()
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise CaseError(f"case {name}: expected_sources must be a list of strings")
    return tuple(item for item in value if item.strip())
