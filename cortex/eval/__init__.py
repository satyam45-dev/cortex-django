"""The evaluation harness: YAML cases through the real agent, graded.

Three metrics are judged by a model with a strict structured verdict, and two
are mechanical. Citation accuracy is deliberately two metrics — the source
overlap and the judged snippet support — so a regression names its half.
"""

from cortex.eval.cases import CATEGORIES, Case, CaseError, load_cases, parse_case
from cortex.eval.grade import (
    METRIC_NAMES,
    MetricResult,
    grade_efficiency,
    grade_source_overlap,
    match_sources,
)
from cortex.eval.judge import Grader
from cortex.eval.report import (
    CaseResult,
    PassRate,
    Summary,
    persist,
    render,
    summarize,
    write_jsonl,
)
from cortex.eval.runner import EVAL_USER_EMAIL, Runner

__all__ = [
    "CATEGORIES",
    "EVAL_USER_EMAIL",
    "METRIC_NAMES",
    "Case",
    "CaseError",
    "CaseResult",
    "Grader",
    "MetricResult",
    "PassRate",
    "Runner",
    "Summary",
    "grade_efficiency",
    "grade_source_overlap",
    "load_cases",
    "match_sources",
    "parse_case",
    "persist",
    "render",
    "summarize",
    "write_jsonl",
]
