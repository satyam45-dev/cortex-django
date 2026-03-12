"""Loading the committed demo fixtures into Jira, Notion and Gmail.

Split out of the management command so each source's logic can be exercised
against a mocked transport: every function here takes an already-constructed
client, and the command is left with building those clients and printing
progress. Nothing in this package reads settings.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Where one line of progress goes; the command passes `self.stdout.write`.
Progress = Callable[[str], None]

FIXTURE_FILES = ("company.json", "issues.json", "notion.json", "gmail.json")


class SeedError(Exception):
    """A fixture or a target that the seeder will not write."""


@dataclass
class Counts:
    """What one source's seed did, for the closing summary line."""

    created: int = 0
    skipped: int = 0
    failed: int = 0

    def __str__(self) -> str:
        return f"created {self.created}, skipped {self.skipped}, failed {self.failed}"


def read_fixture(directory: Path, name: str) -> Any:
    """Decode one fixture file, naming the path when it is missing or malformed."""
    path = directory / name
    try:
        raw = path.read_text()
    except OSError as exc:
        raise SeedError(f"read {path}: {exc}") from exc
    try:
        return json.loads(raw)
    except ValueError as exc:
        raise SeedError(f"parse {path}: {exc}") from exc


def as_mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def mappings(value: Any) -> list[Mapping[str, Any]]:
    """A JSON array narrowed to its object entries."""
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, Mapping)]


def text(node: Mapping[str, Any], key: str) -> str:
    value = node.get(key)
    return value.strip() if isinstance(value, str) else ""


def text_list(node: Mapping[str, Any], key: str) -> list[str]:
    value = node.get(key)
    if not isinstance(value, list):
        return []
    return [item.strip() for item in value if isinstance(item, str) and item.strip()]
