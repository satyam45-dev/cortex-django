"""`search_knowledge_base`, against the real pgvector index.

The rows are written and read through Postgres rather than mocked: the `<=>`
ordering, the opclass the index was built with, and the text-to-vector cast are
the parts most likely to be wrong, and a fake would agree with whatever the code
did.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

import pytest

from cortex.models import Document, DocumentChunk
from cortex.rag.search import TOOL_NAME, SearchKnowledgeBaseTool
from cortex.tools import InvalidArgumentError

pytestmark = pytest.mark.django_db

DIMENSIONS = 1536


def unit(*leading: float) -> list[float]:
    """A normalized vector whose first coordinates the test chooses, so cosine
    distance between two of them is predictable."""
    values = list(leading) + [0.0] * (DIMENSIONS - len(leading))
    norm = math.sqrt(sum(value * value for value in values)) or 1.0
    return [value / norm for value in values]


class StubEmbedder:
    """Returns the vector the test wants for the query."""

    def __init__(self, vector: list[float] | None = None, error: Exception | None = None) -> None:
        self._vector = vector if vector is not None else unit(1.0)
        self._error = error
        self.queries: list[str] = []

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        self.queries.extend(texts)
        if self._error is not None:
            raise self._error
        return [self._vector for _ in texts]

    def generate(self, req: Any) -> Any: ...
    def generate_with_tools(self, req: Any, tools: Any) -> Any: ...
    def generate_structured(self, req: Any, schema: Any) -> Any: ...


def a_document(
    source: str = "jira",
    external_id: str = "ATLAS-12",
    title: str = "Integrate refunds API",
    url: str = "https://jira.test/browse/ATLAS-12",
    when: datetime | None = None,
) -> Document:
    return Document.objects.create(
        source=source,
        external_id=external_id,
        title=title,
        url=url,
        content="body",
        content_hash=f"hash-{source}-{external_id}",
        source_timestamp=when,
    )


def a_chunk(document: Document, index: int, content: str, vector: list[float]) -> DocumentChunk:
    return DocumentChunk.objects.create(
        document=document, chunk_index=index, content=content, embedding=vector
    )


def a_tool(embedder: StubEmbedder | None = None, **options: Any) -> SearchKnowledgeBaseTool:
    return SearchKnowledgeBaseTool(
        embedder=embedder or StubEmbedder(),
        sources=options.pop("sources", ["gmail", "jira", "notion"]),
        **options,
    )


# --------------------------------------------------------------- arguments --


@pytest.mark.parametrize(
    "args",
    ["not json", '{"query": ""}', '{"query": "   "}', '{"query": 4}', "[]"],
)
def test_bad_arguments_are_not_worth_a_retry(args: str) -> None:
    """`InvalidArgumentError` is what tells the loop not to try again."""
    with pytest.raises(InvalidArgumentError):
        a_tool().execute(args)


def test_an_unknown_source_names_the_ones_that_exist() -> None:
    with pytest.raises(InvalidArgumentError) as caught:
        a_tool().execute('{"query": "refunds", "source": "confluence"}')

    message = str(caught.value)
    assert "confluence" in message
    assert "gmail, jira, notion" in message


def test_the_schema_interpolates_the_configured_sources() -> None:
    schema = a_tool(sources=["jira", "notion"]).schema

    assert "jira, notion" in schema["properties"]["source"]["description"]
    assert schema["required"] == ["query"]
    assert schema["additionalProperties"] is False


def test_the_tool_is_named_as_the_model_calls_it() -> None:
    assert a_tool().name == TOOL_NAME == "search_knowledge_base"


# ------------------------------------------------------------------ results --


def test_results_render_one_block_per_chunk_with_its_similarity() -> None:
    document = a_document(when=datetime(2026, 6, 14, tzinfo=UTC))
    a_chunk(document, 0, "The vendor slipped the integration date.", unit(1.0))
    a_chunk(document, 1, "Procurement was notified.", unit(1.0, 0.2))

    result = a_tool(StubEmbedder(unit(1.0))).execute('{"query": "when did the vendor slip?"}')

    assert result.content.startswith('2 indexed passages matched "when did the vendor slip?".\n')
    assert (
        "1. [jira ATLAS-12] Integrate refunds API (similarity 1.00, 2026-06-14)" in result.content
    )
    assert "   https://jira.test/browse/ATLAS-12" in result.content
    assert "   The vendor slipped the integration date." in result.content


def test_results_are_ordered_by_cosine_distance() -> None:
    near = a_document(external_id="ATLAS-1")
    far = a_document(external_id="ATLAS-2")
    a_chunk(far, 0, "unrelated", unit(0.0, 1.0))
    a_chunk(near, 0, "the closest passage", unit(1.0))

    result = a_tool(StubEmbedder(unit(1.0))).execute('{"query": "anything"}')

    assert result.content.index("the closest passage") < result.content.index("unrelated")
    assert result.evidence[0].external_id == "ATLAS-1"


def test_a_missing_title_renders_as_untitled_but_is_not_invented_in_evidence() -> None:
    document = a_document(title="", url="")
    a_chunk(document, 0, "body text", unit(1.0))

    result = a_tool().execute('{"query": "anything"}')

    assert "(untitled)" in result.content
    assert result.evidence[0].title == ""


def test_evidence_is_one_item_per_document() -> None:
    """Three passages from the same page are one source; emitting three would
    give the run three citation numbers pointing at the same URL."""
    document = a_document(source="notion", external_id="page-1")
    for index in range(3):
        a_chunk(document, index, f"passage {index}", unit(1.0, index / 10))

    result = a_tool(StubEmbedder(unit(1.0))).execute('{"query": "anything"}')

    assert len(result.evidence) == 1
    assert result.evidence[0].external_id == "page-1"
    # The first (highest-scoring) chunk supplies the snippet.
    assert result.evidence[0].snippet == "passage 0"


def test_a_snippet_is_capped() -> None:
    document = a_document()
    a_chunk(document, 0, "word " * 200, unit(1.0))

    result = a_tool().execute('{"query": "anything"}')

    assert len(result.evidence[0].snippet) <= 301
    assert result.evidence[0].snippet.endswith("…")


def test_an_absent_source_timestamp_stays_none() -> None:
    """An absent timestamp is honest, a zero one is not."""
    document = a_document(when=None)
    a_chunk(document, 0, "body", unit(1.0))

    result = a_tool().execute('{"query": "anything"}')

    assert result.evidence[0].timestamp is None


def test_a_source_filter_restricts_the_search() -> None:
    jira = a_document(source="jira", external_id="ATLAS-1")
    notion = a_document(source="notion", external_id="page-1")
    a_chunk(jira, 0, "jira passage", unit(1.0))
    a_chunk(notion, 0, "notion passage", unit(1.0))

    result = a_tool().execute('{"query": "anything", "source": "notion"}')

    assert 'matched "anything" in notion.' in result.content
    assert "notion passage" in result.content
    assert "jira passage" not in result.content


def test_the_top_k_is_the_only_cut() -> None:
    """No similarity threshold: the score is surfaced so the model can judge."""
    document = a_document()
    for index in range(12):
        a_chunk(document, index, f"passage {index}", unit(1.0, index))

    result = a_tool(limit=3).execute('{"query": "anything"}')

    assert result.content.startswith("3 indexed passages matched")


# ------------------------------------------------------- the two empty cases --


def test_an_empty_index_says_so() -> None:
    result = a_tool().execute('{"query": "anything"}')

    assert "The knowledge base is empty" in result.content
    assert result.evidence == ()


def test_a_query_that_matches_nothing_is_a_cue_to_rephrase() -> None:
    """A title-only page is indexed with no chunks, so the scope has documents
    and the search still returns none — which is a no-match, not an empty
    index."""
    a_document(source="notion", external_id="page-1")

    result = a_tool().execute('{"query": "refunds", "source": "notion"}')

    assert 'No indexed content matched "refunds"' in result.content
    assert "empty" not in result.content


def test_a_failing_count_reports_no_match_rather_than_an_empty_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Claiming the index is empty stops the agent using the tool for the rest of
    the run, so the claim is only made on a definite answer."""

    class Exploding:
        def all(self) -> Any:
            raise RuntimeError("count failed")

        def filter(self, **kwargs: Any) -> Any:
            raise RuntimeError("count failed")

    monkeypatch.setattr(Document, "objects", Exploding())

    result = a_tool().execute('{"query": "refunds"}')

    assert 'No indexed content matched "refunds"' in result.content
    assert "empty" not in result.content


# ------------------------------------------------------------- embed errors --


def test_an_embedding_failure_is_sanitized() -> None:
    import httpx2
    import openai

    request = httpx2.Request("POST", "https://api.openai.com/v1/embeddings")
    leaky = openai.AuthenticationError(
        message="Incorrect API key sk-live-SECRET99",
        response=httpx2.Response(401, request=request, text="sk-live-SECRET99"),
        body=None,
    )

    with pytest.raises(RuntimeError) as caught:
        a_tool(StubEmbedder(error=leaky)).execute('{"query": "anything"}')

    message = str(caught.value)
    assert "https://api.openai.com/v1/embeddings" not in message
    assert "sk-live-SECRET99" not in message
