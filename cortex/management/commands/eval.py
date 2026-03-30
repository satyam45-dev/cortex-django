"""`manage.py eval` — run the evaluation suite against the real agent.

Each case in `evals/cases/*.yaml` becomes one agent run — the same orchestrator,
tool registry and credentials the server uses — and is then graded. Per-case
detail goes to `evals/results/*.jsonl`; the summary is printed and persisted to
`eval_runs` so quality is comparable across commits.
"""

from __future__ import annotations

import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError

from cortex.agent.orchestrator import Orchestrator
from cortex.eval import (
    Case,
    CaseError,
    Grader,
    Runner,
    load_cases,
    persist,
    render,
    summarize,
    write_jsonl,
)
from cortex.eval.runner import DEFAULT_CONCURRENCY, EVAL_USER_EMAIL
from cortex.llm import build_provider

CASES_DIR = Path(settings.BASE_DIR) / "evals" / "cases"
RESULTS_DIR = Path(settings.BASE_DIR) / "evals" / "results"


class Command(BaseCommand):
    help = "Run the evaluation suite and report per-metric pass rates."

    def add_arguments(self, parser: Any) -> None:
        parser.add_argument("--case", default="", help="run only the case with this id")
        parser.add_argument("--category", default="", help="run only cases in this category")
        parser.add_argument(
            "--concurrency", type=int, default=DEFAULT_CONCURRENCY, help="cases run in parallel"
        )
        parser.add_argument(
            "--user", default=EVAL_USER_EMAIL, help="email owning the eval's conversations"
        )

    def handle(self, *args: Any, **options: Any) -> None:
        try:
            cases = _selected(load_cases(CASES_DIR), options["case"], options["category"])
        except CaseError as exc:
            raise CommandError(str(exc)) from exc

        provider = build_provider()
        # Judges run on the MAIN model, not the utility one: their verdicts are
        # the recorded quality numbers, so judge noise costs more than judge
        # tokens.
        model = str(settings.LLM_MODEL)
        runner = Runner(
            orchestrator=Orchestrator(provider=provider, registry=_demo_registry(), model=model),
            grader=Grader(provider, model),
            model=model,
            concurrency=int(options["concurrency"]),
            user_email=str(options["user"]),
        )

        # Stamped once and reused, so the filename, the stored row and the
        # printed header all carry the same timestamp.
        started_at = datetime.now(UTC)
        git_sha = _git_sha()
        self.stdout.write(f"cases: {len(cases)}   sha: {git_sha}\n")

        results = runner.run(cases)
        summary = summarize(results)

        path = write_jsonl(RESULTS_DIR, git_sha, started_at, results)
        persist(git_sha, started_at, summary)
        self.stdout.write("\n" + render(summary))
        self.stdout.write(f"results: {path}\n")


def _selected(cases: list[Case], case_id: str, category: str) -> list[Case]:
    if case_id:
        chosen = [case for case in cases if case.id == case_id]
        if not chosen:
            raise CaseError(f"no case with id {case_id!r} in evals/cases")
        return chosen
    if category:
        chosen = [case for case in cases if case.category == category]
        if not chosen:
            raise CaseError(f"no cases in category {category!r}")
        return chosen
    return cases


def _demo_registry() -> Any:
    """Imported lazily, like the worker's: constructing it pulls in every
    upstream client."""
    from cortex.tools.registry import build_demo_registry

    return build_demo_registry()


def _git_sha() -> str:
    """The commit the numbers belong to. "unknown" rather than a failure: a
    tarball checkout with no git metadata should still be able to run evals."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=settings.BASE_DIR,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return out.stdout.strip() or "unknown"
