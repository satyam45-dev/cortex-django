"""The two mechanical metrics, and the shape every metric reports in.

Citation accuracy is deliberately two metrics — the mechanical source overlap
and the judged snippet support — so a regression names its half.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from cortex.eval.cases import Case
from cortex.models import Evidence

METRIC_CORRECTNESS = "correctness"
METRIC_FAITHFULNESS = "faithfulness"
METRIC_CITATION_SOURCES = "citation_sources"
METRIC_CITATION_SUPPORT = "citation_support"
METRIC_EFFICIENCY = "efficiency"

# The fixed reporting order.
METRIC_NAMES = (
    METRIC_CORRECTNESS,
    METRIC_FAITHFULNESS,
    METRIC_CITATION_SOURCES,
    METRIC_CITATION_SUPPORT,
    METRIC_EFFICIENCY,
)


@dataclass(frozen=True)
class MetricResult:
    """One graded metric for one case."""

    passed: bool
    # The judge's reasoning, or which expected sources went unmatched.
    detail: str = ""
    # Set when the GRADING failed rather than the agent. Kept apart from a
    # genuine verdict so a burst of 429s on the judge model is not persisted as
    # a quality regression.
    error: str = ""

    def as_json(self) -> dict[str, object]:
        out: dict[str, object] = {"pass": self.passed}
        if self.detail:
            out["detail"] = self.detail
        if self.error:
            out["error"] = self.error
        return out


def match_sources(
    expected: Sequence[str], evidence: Sequence[Evidence]
) -> tuple[list[str], list[str]]:
    """Which expected sources were found among the run's evidence, and which
    were not.

    A source matches when it is a case-insensitive substring of a row's
    `external_id`, `title` or `url`.
    """
    matched: list[str] = []
    missing: list[str] = []
    for want in expected:
        needle = want.strip().lower()
        if needle and any(_matches(needle, row) for row in evidence):
            matched.append(want)
        else:
            missing.append(want)
    return matched, missing


def _matches(needle: str, row: Evidence) -> bool:
    return any(needle in (value or "").lower() for value in (row.external_id, row.title, row.url))


def grade_source_overlap(case: Case, evidence: Sequence[Evidence]) -> MetricResult:
    """Passes when every expected source matched something the run gathered.

    A negative case has no expected sources and passes vacuously — the honesty
    of its answer is correctness's job.
    """
    if not case.expected_sources:
        return MetricResult(passed=True, detail="no expected sources")
    matched, missing = match_sources(case.expected_sources, evidence)
    if missing:
        return MetricResult(
            passed=False,
            detail=(
                f"matched {len(matched)}/{len(case.expected_sources)} expected sources; "
                f"missing: {'; '.join(missing)}"
            ),
        )
    return MetricResult(passed=True, detail=f"matched all {len(matched)} expected sources")


def grade_efficiency(case: Case, tool_calls: int) -> MetricResult:
    """Passes when the run stayed within its tool-call budget."""
    detail = f"{tool_calls} tool calls, budget {case.max_tool_calls}"
    return MetricResult(passed=tool_calls <= case.max_tool_calls, detail=detail)
