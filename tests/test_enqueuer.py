"""The queue boundary.

The invariant worth a test of its own is structural: **the API layer must never
import Celery**, exactly as the Go API never imports River. It is the reason
every handler test in this suite runs with no broker, no worker and no queue
configuration — and it is the kind of property a single convenient import
quietly destroys.
"""

from __future__ import annotations

import ast
import uuid
from pathlib import Path
from typing import Any
from unittest import mock

import pytest

from cortex.tasks import CeleryEnqueuer, Enqueuer, get_enqueuer, use_enqueuer
from cortex.tasks.names import (
    AGENT_RUN_QUEUE,
    AGENT_RUN_TASK,
    INDEX_SOURCE_QUEUE,
    INDEX_SOURCE_TASK,
    WRITE_ACTION_QUEUE,
)

API_PACKAGE = Path(__file__).resolve().parent.parent / "cortex" / "api"


def imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text())
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    return names


@pytest.mark.parametrize("module", sorted(API_PACKAGE.glob("*.py")), ids=lambda p: p.name)
def test_no_module_in_the_api_layer_imports_celery(module: Path) -> None:
    """Checked by reading the source rather than by importing it: an import that
    only happens inside a function would still be a dependency, and `celery` is
    installed in this environment so a runtime check would pass regardless."""
    offenders = {name for name in imported_modules(module) if name.split(".")[0] == "celery"}

    assert not offenders, f"{module.name} imports {sorted(offenders)}"


def test_the_default_enqueuer_is_the_celery_one() -> None:
    assert isinstance(get_enqueuer(), CeleryEnqueuer)


def test_an_override_replaces_the_enqueuer_and_is_restored() -> None:
    class Stub:
        def enqueue_agent_run(self, run_id: uuid.UUID) -> None: ...
        def enqueue_index_source(self, source: str) -> None: ...
        def enqueue_execute_write(self, action_id: uuid.UUID) -> None: ...
        def enqueue_resume_run(self, run_id: uuid.UUID) -> None: ...
        def newest_finalized_index_job(self) -> None:
            return None

    stub: Enqueuer = Stub()
    with use_enqueuer(stub):
        assert get_enqueuer() is stub
    assert get_enqueuer() is not stub


def test_each_kind_of_work_goes_to_its_own_queue() -> None:
    """The split is the design rather than packaging: a full crawl runs for
    minutes and hundreds of API calls, and sharing a queue would let one reindex
    stall the runs a person is watching."""
    sent: list[tuple[str, dict[str, Any]]] = []

    class FakeApp:
        def send_task(self, name: str, **kwargs: Any) -> None:
            sent.append((name, kwargs))

    enqueuer = CeleryEnqueuer()
    run_id = uuid.uuid4()
    with mock.patch("celery.current_app", FakeApp()):
        enqueuer.enqueue_agent_run(run_id)
        enqueuer.enqueue_index_source("jira")
        enqueuer.enqueue_execute_write(run_id)
        enqueuer.enqueue_resume_run(run_id)

    assert sent[0] == (AGENT_RUN_TASK, {"args": [str(run_id)], "queue": AGENT_RUN_QUEUE})
    assert sent[1] == (INDEX_SOURCE_TASK, {"args": ["jira"], "queue": INDEX_SOURCE_QUEUE})
    assert sent[2][1]["queue"] == WRITE_ACTION_QUEUE
    # A resume *is* an agent run, and giving it separate concurrency would let a
    # burst of approvals drive more loops at once than the iteration budget
    # assumes.
    assert sent[3][1]["queue"] == AGENT_RUN_QUEUE


@pytest.mark.django_db
def test_the_index_job_marker_reports_the_newest_finish() -> None:
    """River exposed its own job table for this; Celery has no equivalent, so
    the marker is a row the indexing task writes itself. "Never" is the honest
    answer until one has finished."""
    from cortex.models import IndexJob
    from cortex.tasks.index import record_finished

    assert CeleryEnqueuer().newest_finalized_index_job() is None

    record_finished("notion")
    record_finished("jira")

    newest = CeleryEnqueuer().newest_finalized_index_job()
    assert newest is not None
    assert newest == IndexJob.objects.get(source="jira").finished_at


def test_the_tasks_registered_with_celery_match_the_names_the_enqueuer_sends() -> None:
    """The two sides are joined only by string equality: a typo on either one
    produces a message no worker accepts, and nothing fails until a run silently
    never starts."""
    from config.celery import app

    app.loader.import_default_modules()

    assert AGENT_RUN_TASK in app.tasks
    assert "cortex.reap_pending_runs" in app.tasks


def test_the_reaper_is_scheduled_in_the_worker_process() -> None:
    """Scheduled inside the worker (`celery -A config worker -B`) rather than as
    a second service: the host charges per service and a once-a-minute sweep
    does not justify one."""
    from django.conf import settings

    schedule = settings.CELERY_BEAT_SCHEDULE
    assert any(entry["task"] == "cortex.reap_pending_runs" for entry in schedule.values())
