"""The indexer: content-hash idempotence, write ordering, and sanitized errors.

The embedder is a counting fake, so "the second run makes zero embedding calls"
is an assertion rather than a hope — that property is the whole reason the
content hash exists, and it is the only part of indexing that costs money.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pytest

from cortex.models import Document as DocumentRow
from cortex.models import DocumentChunk
from cortex.rag.indexer import Indexer, IndexingError, UnknownSourceError, content_hash
from cortex.rag.vector import format_vector
from cortex.tools import Document

pytestmark = pytest.mark.django_db

DIMENSIONS = 1536


class CountingEmbedder:
    """Records every batch it was asked to embed."""

    def __init__(self, error: Exception | None = None, vectors: int | None = None) -> None:
        self.batches: list[list[str]] = []
        self._error = error
        self._vectors = vectors

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        self.batches.append(list(texts))
        if self._error is not None:
            raise self._error
        count = len(texts) if self._vectors is None else self._vectors
        return [[0.1] * DIMENSIONS for _ in range(count)]

    @property
    def calls(self) -> int:
        return len(self.batches)

    @property
    def embedded(self) -> int:
        return sum(len(batch) for batch in self.batches)

    # Unused halves of the Provider protocol, present so the indexer can take it.
    def generate(self, req: Any) -> Any: ...
    def generate_with_tools(self, req: Any, tools: Any) -> Any: ...
    def generate_structured(self, req: Any, schema: Any) -> Any: ...


class FakeSource:
    """A crawl whose documents the test decides."""

    def __init__(self, name: str, *documents: Document) -> None:
        self._name = name
        self.documents = list(documents)
        self.crawls = 0

    def name(self) -> str:
        return self._name

    def fetch_all(self) -> list[Document]:
        self.crawls += 1
        return list(self.documents)


def a_document(external_id: str = "page-1", **fields: Any) -> Document:
    defaults: dict[str, Any] = {
        "source": "notion",
        "external_id": external_id,
        "title": "Refunds rollout plan",
        "url": "https://notion.test/page-1",
        "content": "The vendor slipped.\n\nProcurement was told the same day.",
    }
    defaults.update(fields)
    return Document(**defaults)


def an_indexer(source: FakeSource, embedder: CountingEmbedder, **options: Any) -> Indexer:
    settings: dict[str, Any] = {
        "max_documents": 400,
        "chunk_tokens": 500,
        "overlap_tokens": 50,
    }
    settings.update(options)
    return Indexer(embedder=embedder, sources=[source], **settings)


# ------------------------------------------------------------- idempotence --


def test_a_second_run_over_unchanged_content_embeds_nothing() -> None:
    source = FakeSource("notion", a_document())
    embedder = CountingEmbedder()
    indexer = an_indexer(source, embedder)

    first = indexer.index_source("notion")
    assert first.changed == 1
    assert first.embedded == first.chunks > 0
    assert embedder.calls == 1

    second = indexer.index_source("notion")

    assert second.unchanged == second.fetched == 1
    assert second.changed == 0
    assert second.embedded == 0
    assert embedder.calls == 1


def test_renaming_a_page_changes_the_hash() -> None:
    """Title and URL are in the hash because both are rendered in citations — a
    page renamed with its text untouched has to be re-stored."""
    source = FakeSource("notion", a_document())
    embedder = CountingEmbedder()
    indexer = an_indexer(source, embedder)
    indexer.index_source("notion")

    source.documents = [a_document(title="Refunds rollout plan (v2)")]
    stats = indexer.index_source("notion")

    assert stats.changed == 1
    assert embedder.calls == 2
    assert DocumentRow.objects.get(external_id="page-1").title.endswith("(v2)")


def test_moving_text_between_the_title_and_the_body_changes_the_hash() -> None:
    """The NUL separator property."""
    joined = content_hash(a_document(title="ab", content="c"))
    moved = content_hash(a_document(title="a", content="bc"))

    assert joined != moved


# ------------------------------------------------------------ write order --


def test_a_document_with_no_chunks_is_still_upserted() -> None:
    """A Notion page with a title and no body is a real thing to cite."""
    source = FakeSource("notion", a_document(content="   "))
    embedder = CountingEmbedder()

    stats = an_indexer(source, embedder).index_source("notion")

    assert stats.changed == 1
    assert stats.chunks == 0
    assert embedder.calls == 0
    assert DocumentRow.objects.filter(external_id="page-1").exists()
    assert DocumentChunk.objects.count() == 0


def test_changed_content_replaces_the_old_chunks_rather_than_updating_them() -> None:
    """Chunk boundaries move when the content changes, so chunk 3 of the old text
    and chunk 3 of the new one are not the same passage."""
    source = FakeSource("notion", a_document(content="one\n\ntwo\n\nthree"))
    embedder = CountingEmbedder()
    indexer = an_indexer(source, embedder, chunk_tokens=2, overlap_tokens=0)
    indexer.index_source("notion")
    before = DocumentChunk.objects.count()
    assert before > 1

    source.documents = [a_document(content="entirely different text")]
    indexer.index_source("notion")

    contents = list(DocumentChunk.objects.values_list("content", flat=True))
    assert all("one" not in content for content in contents)
    assert DocumentChunk.objects.count() != before or contents


def test_a_failed_chunk_write_leaves_the_stored_hash_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hash first and chunks second would let a half-written document be marked
    current with nothing behind it, and every later run would skip it."""
    source = FakeSource("notion", a_document(content="one\n\ntwo\n\nthree"))
    embedder = CountingEmbedder()
    indexer = an_indexer(source, embedder, chunk_tokens=2, overlap_tokens=0)
    indexer.index_source("notion")
    original = DocumentRow.objects.get(external_id="page-1").content_hash

    source.documents = [a_document(content="four\n\nfive\n\nsix")]
    seen: list[int] = []
    real_create = DocumentChunk.objects.create

    def fail_on_the_second(**kwargs: Any) -> Any:
        seen.append(1)
        if len(seen) == 2:
            raise RuntimeError("chunk write failed")
        return real_create(**kwargs)

    monkeypatch.setattr(DocumentChunk.objects, "create", fail_on_the_second)

    with pytest.raises(RuntimeError):
        indexer.index_source("notion")

    assert DocumentRow.objects.get(external_id="page-1").content_hash == original


# ------------------------------------------------------- crawl hygiene ----


def test_a_duplicate_external_id_within_one_crawl_is_dropped(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The second upsert would overwrite the first and leave orphaned chunks."""
    source = FakeSource(
        "notion",
        a_document(title="first"),
        a_document(title="second"),
    )

    with caplog.at_level("WARNING", logger="cortex.rag.indexer"):
        stats = an_indexer(source, CountingEmbedder()).index_source("notion")

    assert stats.fetched == 2
    assert stats.changed == 1
    assert "duplicate document id" in caplog.text
    assert DocumentRow.objects.get(external_id="page-1").title == "first"


def test_a_document_with_a_blank_external_id_is_skipped(
    caplog: pytest.LogCaptureFixture,
) -> None:
    source = FakeSource("notion", a_document(external_id="  "))

    with caplog.at_level("WARNING", logger="cortex.rag.indexer"):
        stats = an_indexer(source, CountingEmbedder()).index_source("notion")

    assert stats.changed == 0
    assert "no external id" in caplog.text
    assert DocumentRow.objects.count() == 0


def test_a_crawl_is_truncated_to_the_cap(caplog: pytest.LogCaptureFixture) -> None:
    source = FakeSource("notion", *[a_document(f"page-{i}") for i in range(5)])

    with caplog.at_level("WARNING", logger="cortex.rag.indexer"):
        stats = an_indexer(source, CountingEmbedder(), max_documents=2).index_source("notion")

    assert stats.fetched == 2
    assert "more documents than the cap allows" in caplog.text


def test_an_unknown_source_raises_its_own_error() -> None:
    """A distinct class, not a string match, so the task layer can tell a
    permanent failure from a transient one."""
    indexer = an_indexer(FakeSource("notion"), CountingEmbedder())

    with pytest.raises(UnknownSourceError) as caught:
        indexer.index_source("confluence")

    assert "notion" in str(caught.value)
    assert indexer.sources() == ["notion"]


# -------------------------------------------------------------- embedding --


def test_embedding_errors_are_sanitized() -> None:
    """The raw provider error formats the request URL and the upstream body, and
    this message is stored on the task and logged."""
    import httpx2
    import openai

    request = httpx2.Request("POST", "https://api.openai.com/v1/embeddings")
    leaky = openai.AuthenticationError(
        message="Incorrect API key sk-live-SECRET99",
        response=httpx2.Response(401, request=request, text="sk-live-SECRET99"),
        body=None,
    )
    source = FakeSource("notion", a_document())

    with pytest.raises(IndexingError) as caught:
        an_indexer(source, CountingEmbedder(error=leaky)).index_source("notion")

    message = str(caught.value)
    assert "https://api.openai.com/v1/embeddings" not in message
    assert "sk-live-SECRET99" not in message
    assert "401" in message


def test_a_vector_count_mismatch_is_its_own_error() -> None:
    source = FakeSource("notion", a_document())

    with pytest.raises(IndexingError, match="vectors for"):
        an_indexer(source, CountingEmbedder(vectors=0)).index_source("notion")


def test_chunks_are_batched_across_documents() -> None:
    """One request per chunk would turn a 400-document index into thousands of
    round trips."""
    documents = [a_document(f"page-{i}", content=f"body {i}") for i in range(5)]
    source = FakeSource("notion", *documents)
    embedder = CountingEmbedder()

    stats = an_indexer(source, embedder, embed_batch=100).index_source("notion")

    assert stats.chunks == 5
    assert embedder.calls == 1
    assert embedder.embedded == 5


def test_a_small_batch_size_splits_the_flat_list() -> None:
    documents = [a_document(f"page-{i}", content=f"body {i}") for i in range(5)]
    embedder = CountingEmbedder()

    an_indexer(FakeSource("notion", *documents), embedder, embed_batch=2).index_source("notion")

    assert [len(batch) for batch in embedder.batches] == [2, 2, 1]


# ---------------------------------------------------------------- vectors --


def test_a_vector_is_rendered_in_pgvector_text_form() -> None:
    assert format_vector([0.1, -0.25, 0.0]) == "[0.1,-0.25,0]"


def test_a_stored_vector_survives_the_round_trip() -> None:
    source = FakeSource("notion", a_document())
    an_indexer(source, CountingEmbedder()).index_source("notion")

    stored = DocumentChunk.objects.first()
    assert stored is not None
    assert len(stored.embedding) == DIMENSIONS
