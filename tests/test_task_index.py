"""The index task's crawl lease.

River had `UniqueOpts` and deduped at the enqueue; Celery has no equivalent, so
the dedupe is explicit and lives in the task. This is the one named divergence
in the refresh path, so it gets its own tests.
"""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import pytest
from django.utils import timezone

from cortex.models import IndexJob
from cortex.tasks.index import CRAWL_LEASE, claim, index_source, record_finished, release

pytestmark = pytest.mark.django_db


class CountingIndexer:
    """Stands in for the real crawl: what matters is whether it ran at all."""

    def __init__(self) -> None:
        self.crawled: list[str] = []

    def index_source(self, name: str) -> Any:
        from cortex.rag.indexer import IndexStats

        self.crawled.append(name)
        return IndexStats(source=name)


@pytest.fixture
def indexer(monkeypatch: pytest.MonkeyPatch) -> CountingIndexer:
    counting = CountingIndexer()
    monkeypatch.setattr("cortex.tasks.index.build_indexer", lambda: counting)
    return counting


def test_a_crawl_takes_the_lease_and_gives_it_back(indexer: CountingIndexer) -> None:
    index_source("jira")

    assert indexer.crawled == ["jira"]
    row = IndexJob.objects.get(source="jira")
    assert row.locked_until is None
    assert row.finished_at is not None


def test_a_second_crawl_beside_one_in_flight_is_a_no_op(indexer: CountingIndexer) -> None:
    assert claim("jira") is True

    index_source("jira")

    assert indexer.crawled == []


def test_a_different_source_is_not_blocked(indexer: CountingIndexer) -> None:
    claim("jira")

    index_source("notion")

    assert indexer.crawled == ["notion"]


def test_an_expired_lease_does_not_wedge_the_source(indexer: CountingIndexer) -> None:
    """A worker killed mid-crawl must not lock its source out forever."""
    IndexJob.objects.create(source="jira", locked_until=timezone.now() - timedelta(seconds=1))

    index_source("jira")

    assert indexer.crawled == ["jira"]


def test_the_lease_is_released_even_when_the_crawl_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Exploding:
        def index_source(self, name: str) -> Any:
            raise RuntimeError("rate limited upstream")

    monkeypatch.setattr("cortex.tasks.index.build_indexer", lambda: Exploding())

    with pytest.raises(RuntimeError):
        index_source("jira")

    assert IndexJob.objects.get(source="jira").locked_until is None


def test_a_failed_crawl_never_stamps_a_finish(monkeypatch: pytest.MonkeyPatch) -> None:
    """The cooldown is measured from a FINISHED crawl, so a failure must not
    start one."""

    class Exploding:
        def index_source(self, name: str) -> Any:
            raise RuntimeError("rate limited upstream")

    monkeypatch.setattr("cortex.tasks.index.build_indexer", lambda: Exploding())

    with pytest.raises(RuntimeError):
        index_source("jira")

    assert IndexJob.objects.get(source="jira").finished_at is None


def test_an_unknown_source_is_not_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    class Unknown:
        def index_source(self, name: str) -> Any:
            from cortex.rag.indexer import UnknownSourceError

            raise UnknownSourceError(name)

    monkeypatch.setattr("cortex.tasks.index.build_indexer", lambda: Unknown())

    index_source("slack")

    assert IndexJob.objects.get(source="slack").locked_until is None


def test_nothing_configured_takes_no_lease(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("cortex.tasks.index.build_indexer", lambda: None)

    index_source("jira")

    assert not IndexJob.objects.exists()


def test_the_lease_has_a_ceiling() -> None:
    claim("jira")

    held = IndexJob.objects.get(source="jira").locked_until
    assert held is not None
    assert held - timezone.now() <= CRAWL_LEASE


def test_releasing_lets_the_next_crawl_in() -> None:
    claim("jira")
    release("jira")

    assert claim("jira") is True


def test_the_finish_stamp_survives_a_release() -> None:
    record_finished("jira")
    stamped = IndexJob.objects.get(source="jira").finished_at

    release("jira")

    assert IndexJob.objects.get(source="jira").finished_at == stamped
