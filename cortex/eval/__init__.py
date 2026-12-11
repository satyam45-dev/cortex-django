"""The evaluation harness: YAML cases through the real agent, graded."""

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
