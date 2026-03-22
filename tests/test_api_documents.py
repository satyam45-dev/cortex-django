"""The Sources view: GET /api/documents, the detail drawer, and Refresh.

Neither listing endpoint is user-scoped — the index belongs to the deployment —
so the assertions here are about the shape the tabs and the search box read,
and about the cooldown that stands in for an admin check on the refresh.
"""

from __future__ import annotations

import json
from datetime import timedelta
from typing import Any
from uuid import uuid4

import pytest
from django.test import Client
from django.utils import timezone

from cortex.models import Document, IndexJob
from cortex.tasks import use_enqueuer
from cortex.utils.snippet import index_fold, snippet_around
from tests.conftest import RecordingEnqueuer

pytestmark = pytest.mark.django_db

JSON = "application/json"
PATH = "/api/documents"
REFRESH = f"{PATH}/refresh"


@pytest.fixture(autouse=True)
def indexed_sources(settings: Any) -> None:
    """Pinned rather than inherited from whatever .env happens to configure."""
    settings.DEMO_JIRA = True
    settings.DEMO_NOTION = True
    settings.DEMO_GMAIL = True


def document(source: str = "jira", **fields: Any) -> Document:
    defaults: dict[str, Any] = {
        "external_id": f"{source}-{uuid4().hex[:8]}",
        "title": "ATLAS-12 Integrate refunds API",
        "url": "https://demo.atlassian.net/browse/ATLAS-12",
        "content": "The refunds work is blocked on the payment provider sandbox.",
        "content_hash": uuid4().hex,
        "source_timestamp": timezone.now(),
    }
    defaults.update(fields)
    return Document.objects.create(source=source, **defaults)


# ------------------------------------------------------------------ list ----


def test_the_listing_carries_the_page_the_counts_and_both_stamps(api_client: Client) -> None:
    document("jira")
    document("notion", title="Launch plan")

    body = api_client.get(PATH).json()

    assert set(body) == {"documents", "counts", "last_indexed", "last_refreshed"}
    assert len(body["documents"]) == 2
    assert body["counts"] == {"jira": 1, "notion": 1}
    assert set(body["last_indexed"]) == {"jira", "notion"}
    # Null before the first crawl finishes, and a real null rather than "".
    assert body["last_refreshed"] is None


def test_a_document_with_no_timestamp_serialises_as_null(api_client: Client) -> None:
    document("jira", source_timestamp=None)

    assert api_client.get(PATH).json()["documents"][0]["source_timestamp"] is None


def test_the_source_filter_narrows_the_page_but_never_the_counts(api_client: Client) -> None:
    """A tab count that zeroes out the moment another tab is selected reads as a
    data bug."""
    document("jira")
    document("notion", title="Launch plan")

    body = api_client.get(PATH, {"source": "jira"}).json()

    assert [row["source"] for row in body["documents"]] == ["jira"]
    assert body["counts"] == {"jira": 1, "notion": 1}


def test_the_counts_honour_the_search(api_client: Client) -> None:
    document("jira", content="blocked on the payment provider")
    document("notion", title="Launch plan", content="nothing to see")

    body = api_client.get(PATH, {"q": "payment"}).json()

    # A source with no matches is ABSENT from the map, not zero: the GROUP BY
    # produces no row, and the contract types it as a partial record.
    assert body["counts"] == {"jira": 1}


def test_an_unknown_source_names_the_ones_that_exist(api_client: Client) -> None:
    response = api_client.get(PATH, {"source": "slack"})

    assert response.status_code == 400
    assert response.json() == {"error": "unknown source slack; expected one of gmail, jira, notion"}


@pytest.mark.parametrize(
    ("raw", "expected"), [("1000", 100), ("0", 1), ("garbage", 25), ("", 25), ("-4", 1)]
)
def test_the_limit_is_clamped_and_defaulted(api_client: Client, raw: str, expected: int) -> None:
    for _ in range(3):
        document("jira")

    body = api_client.get(PATH, {"limit": raw}).json()

    assert len(body["documents"]) == min(expected, 3)


def test_the_offset_pages(api_client: Client) -> None:
    for index in range(3):
        document("jira", source_timestamp=timezone.now() - timedelta(days=index))

    first = api_client.get(PATH, {"limit": "1"}).json()["documents"]
    second = api_client.get(PATH, {"limit": "1", "offset": "1"}).json()["documents"]

    assert first[0]["id"] != second[0]["id"]


def test_the_listing_still_works_without_indexing_configured(
    api_client: Client, settings: Any
) -> None:
    """Only the freshness stamp is missing."""
    settings.DEMO_JIRA = settings.DEMO_NOTION = settings.DEMO_GMAIL = False
    document("jira")

    body = api_client.get(PATH).json()

    assert len(body["documents"]) == 1


def test_last_refreshed_reports_the_finished_crawl(api_client: Client) -> None:
    document("jira")
    IndexJob.objects.create(source="jira", finished_at=timezone.now())

    assert api_client.get(PATH).json()["last_refreshed"] is not None


def test_the_listing_needs_a_caller(anonymous_client: Client) -> None:
    assert anonymous_client.get(PATH).status_code == 401


# ---------------------------------------------------------------- detail ----


def test_the_detail_carries_the_whole_document(api_client: Client) -> None:
    doc = document("jira")

    body = api_client.get(f"{PATH}/{doc.id}").json()

    assert body["id"] == str(doc.id)
    assert body["content"] == doc.content
    assert body["external_id"] == doc.external_id
    assert body["updated_at"]


def test_a_bad_uuid_is_a_bad_request(api_client: Client) -> None:
    response = api_client.get(f"{PATH}/not-a-uuid")

    assert response.status_code == 400
    assert response.json() == {"error": "document id must be a UUID"}


def test_a_missing_document_is_a_not_found(api_client: Client) -> None:
    response = api_client.get(f"{PATH}/{uuid4()}")

    assert response.status_code == 404
    assert response.json() == {"error": "document not found"}


# --------------------------------------------------------------- refresh ----


def test_refresh_queues_every_configured_source(api_client: Client) -> None:
    enqueuer = RecordingEnqueuer()
    with use_enqueuer(enqueuer):
        response = api_client.post(REFRESH, data=json.dumps({}), content_type=JSON)

    assert response.status_code == 202
    assert response.json() == {"queued": ["gmail", "jira", "notion"]}
    assert enqueuer.index_sources == ["gmail", "jira", "notion"]


def test_a_refresh_inside_the_cooldown_says_how_long_to_wait(
    api_client: Client, settings: Any
) -> None:
    settings.INDEX_REFRESH_COOLDOWN = timedelta(minutes=15)
    IndexJob.objects.create(source="jira", finished_at=timezone.now() - timedelta(minutes=1))

    with use_enqueuer(RecordingEnqueuer()):
        response = api_client.post(REFRESH, data=json.dumps({}), content_type=JSON)

    assert response.status_code == 429
    body = response.json()
    assert body["error"] == "refresh_cooldown"
    assert 830 < body["retry_after_seconds"] <= 840
    # Both halves: the header for anything generic, the field for the countdown.
    assert response.headers["Retry-After"] == str(body["retry_after_seconds"])


def test_a_refresh_after_the_cooldown_is_allowed(api_client: Client, settings: Any) -> None:
    settings.INDEX_REFRESH_COOLDOWN = timedelta(minutes=15)
    IndexJob.objects.create(source="jira", finished_at=timezone.now() - timedelta(hours=2))

    with use_enqueuer(RecordingEnqueuer()):
        assert api_client.post(REFRESH, data=json.dumps({}), content_type=JSON).status_code == 202


def test_a_refresh_without_a_content_type_is_refused(api_client: Client) -> None:
    response = api_client.post(REFRESH, data="{}", content_type="text/plain")

    assert response.status_code == 415


def test_a_refresh_with_no_indexing_configured_is_unavailable(
    api_client: Client, settings: Any
) -> None:
    settings.DEMO_JIRA = settings.DEMO_NOTION = settings.DEMO_GMAIL = False

    response = api_client.post(REFRESH, data=json.dumps({}), content_type=JSON)

    assert response.status_code == 503
    assert response.json() == {"error": "indexing is not configured on this server"}


def test_refresh_needs_a_caller(anonymous_client: Client) -> None:
    assert anonymous_client.post(REFRESH, data=json.dumps({}), content_type=JSON).status_code == 401


# --------------------------------------------------------------- snippet ----


def test_the_snippet_windows_around_the_match() -> None:
    content = "x" * 400 + "NEEDLE" + "y" * 400

    snippet = snippet_around(content, "needle")

    assert snippet.startswith("…")
    assert snippet.endswith("…")
    assert "NEEDLE" in snippet
    # 200 characters plus the two ellipses.
    assert len(snippet) == 202


def test_a_short_document_is_returned_whole(api_client: Client) -> None:
    assert snippet_around("short enough", "enough") == "short enough"


def test_the_snippet_starts_at_the_beginning_without_a_query() -> None:
    snippet = snippet_around("x" * 400, "")

    assert not snippet.startswith("…")
    assert snippet.endswith("…")


def test_newlines_become_spaces() -> None:
    assert snippet_around("one\ntwo", "") == "one two"


def test_the_fold_is_per_character_not_per_string() -> None:
    """Lowering a whole string changes its LENGTH for a handful of code points,
    which would misalign every index after one."""
    assert index_fold("aİb", "b") == 2
    assert index_fold("hello", "LL") == 2
    assert index_fold("hello", "zz") == -1
    assert index_fold("hi", "longer") == -1


def test_a_listing_snippet_reflects_the_search(api_client: Client) -> None:
    document("jira", content="a" * 300 + "sandbox outage" + "b" * 300)

    snippet = api_client.get(PATH, {"q": "sandbox"}).json()["documents"][0]["snippet"]

    assert "sandbox outage" in snippet
    assert snippet.startswith("…")
