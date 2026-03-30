"""Aggregating graded cases: the JSONL, the printed table, and the stored row.

Per-case detail stays in the JSONL. The table is for trend lines, not forensics.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import UUID

from cortex.eval.cases import (
    CATEGORY_CROSS_SOURCE,
    CATEGORY_MULTI_HOP,
    CATEGORY_NEGATIVE,
    CATEGORY_SINGLE_HOP,
)
from cortex.eval.grade import METRIC_NAMES, MetricResult
from cortex.models import EvalRun

CATEGORY_ORDER = (
    CATEGORY_SINGLE_HOP,
    CATEGORY_MULTI_HOP,
    CATEGORY_CROSS_SOURCE,
    CATEGORY_NEGATIVE,
)


@dataclass
class CaseResult:
    """One graded case — one line in the JSONL output."""

    case_id: str
    category: str
    run_id: UUID | None = None
    # The agent run's terminal status: completed or failed.
    status: str = ""
    answer: str = ""
    run_error: str = ""
    tool_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: int = 0
    metrics: dict[str, MetricResult] = field(default_factory=dict)
    # Set when the HARNESS could not run the case. Every metric fails; the
    # error names the harness, not the agent.
    harness_error: str = ""

    def as_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "case_id": self.case_id,
            "category": self.category,
            "run_id": str(self.run_id) if self.run_id else None,
            "status": self.status,
            "tool_calls": self.tool_calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "latency_ms": self.latency_ms,
            "metrics": {name: result.as_json() for name, result in self.metrics.items()},
        }
        for key, value in (
            ("answer", self.answer),
            ("run_error", self.run_error),
            ("harness_error", self.harness_error),
        ):
            if value:
                out[key] = value
        return out


@dataclass
class PassRate:
    passed: int = 0
    total: int = 0

    @property
    def rate(self) -> float:
        return self.passed / self.total if self.total else 0.0

    def cell(self) -> str:
        if not self.total:
            return "-"
        return f"{self.passed}/{self.total} ({self.rate * 100:.0f}%)"


@dataclass
class Summary:
    """The aggregate the command prints and `eval_runs` persists."""

    cases: int = 0
    overall: dict[str, PassRate] = field(default_factory=dict)
    by_category: dict[str, dict[str, PassRate]] = field(default_factory=dict)
    # Per metric, the cases whose GRADING failed. Excluded from the pass rates.
    grading_errors: dict[str, int] = field(default_factory=dict)

    def as_json(self) -> dict[str, Any]:
        return {
            "cases": self.cases,
            "overall": {name: vars(rate) for name, rate in self.overall.items()},
            "by_category": {
                category: {name: vars(rate) for name, rate in metrics.items()}
                for category, metrics in self.by_category.items()
            },
            "grading_errors": dict(self.grading_errors),
        }


def summarize(results: Sequence[CaseResult]) -> Summary:
    """Aggregate per-case results into pass rates."""
    summary = Summary(cases=len(results))
    for result in results:
        per_category = summary.by_category.setdefault(result.category, {})
        for metric in METRIC_NAMES:
            graded = result.metrics.get(metric)
            if graded is None:
                continue
            if graded.error:
                summary.grading_errors[metric] = summary.grading_errors.get(metric, 0) + 1
                continue
            overall = summary.overall.setdefault(metric, PassRate())
            category = per_category.setdefault(metric, PassRate())
            overall.total += 1
            category.total += 1
            if graded.passed:
                overall.passed += 1
                category.passed += 1
    return summary


def render(summary: Summary) -> str:
    """The summary as a fixed-width table."""
    extra = sorted(set(summary.by_category) - set(CATEGORY_ORDER))
    columns = [
        category for category in (*CATEGORY_ORDER, *extra) if category in summary.by_category
    ]

    lines = ["metric".ljust(18) + "overall".ljust(9) + "".join(c.ljust(14) for c in columns)]
    for metric in METRIC_NAMES:
        row = metric.ljust(18) + summary.overall.get(metric, PassRate()).cell().ljust(9)
        row += "".join(
            summary.by_category[category].get(metric, PassRate()).cell().ljust(14)
            for category in columns
        )
        lines.append(row)
    if summary.grading_errors:
        errors = ", ".join(
            f"{metric}: {summary.grading_errors[metric]}"
            for metric in METRIC_NAMES
            if summary.grading_errors.get(metric)
        )
        lines.append("")
        lines.append(f"grading errors (excluded from the rates above): {errors}")
    return "\n".join(lines) + "\n"


def results_filename(started_at: datetime, git_sha: str) -> str:
    """The filename, the `eval_runs` row and the printed header all carry one
    timestamp, so a report can be traced back to its detail."""
    return f"{started_at.strftime('%Y-%m-%dT%H-%M-%SZ')}-{git_sha}.jsonl"


def write_jsonl(
    directory: Path, git_sha: str, started_at: datetime, results: Sequence[CaseResult]
) -> Path:
    """One line per case result."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / results_filename(started_at, git_sha)
    path.write_text(
        "".join(json.dumps(result.as_json()) + "\n" for result in results), encoding="utf-8"
    )
    return path


def persist(git_sha: str, started_at: datetime, summary: Summary) -> EvalRun:
    """Record the summary so regressions are visible across runs with one
    query."""
    return EvalRun.objects.create(git_sha=git_sha, started_at=started_at, metrics=summary.as_json())
