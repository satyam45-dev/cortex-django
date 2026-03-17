"""`search_knowledge_base` — semantic search over the indexed corpus.

Ports `internal/rag/search.go`.

The vector index finds the chunk and the relational half supplies the title, URL
and metadata that make it citable — one query, possible only because the vectors
live in the same Postgres as everything else.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

from django.db import connection

from cortex.llm import Provider, safe_error_message
from cortex.rag.vector import format_vector
from cortex.tools import EvidenceItem, InvalidArgumentError, ToolResult, snippet

logger = logging.getLogger(__name__)

TOOL_NAME = "search_knowledge_base"

# Every result is re-sent on every later iteration, so a generous top-k is paid
# for many times over. Eight is enough for the relevant passage to be in there
# when the query is roughly right, and small enough that a wrong query is cheap.
DEFAULT_SEARCH_LIMIT = 8

# Covers BOTH the embedding call and the query.
SEARCH_TIMEOUT = 30.0
MIN_QUERY_TIMEOUT_MS = 1000

DESCRIPTION = (
    "Semantic search over the indexed archive of the demo workspace's Jira issues and their "
    "comments, Notion pages, and email — it does not index user-connected sources. "
    "Use it when you do not know which document holds what you need, when a keyword "
    "search has come back empty, or when the question is about what was written, argued or "
    "decided rather than about current state. It matches meaning, not exact words, so ask it in "
    "the words of the question. The index is a snapshot: never use it for a status, an assignee, "
    "or a date that could have changed — read those from the live source."
)

EMPTY_INDEX = (
    "The knowledge base is empty — nothing has been indexed yet. "
    "Use the live Jira, Notion and Gmail tools instead."
)

# `<=>` is cosine DISTANCE (0 = identical), so similarity is 1 - distance and the
# ordering is ascending. The operator must match the index's vector_cosine_ops or
# the planner silently ignores the index. The parentheses around the WHERE
# disjunction are not decorative: the Go query omits them safely only because it
# is the sole predicate, and any later filter would break without them.
_SEARCH_SQL = """
SELECT c.id AS chunk_id, c.chunk_index, c.content,
       d.id AS document_id, d.source, d.external_id, d.title, d.url, d.metadata,
       d.source_timestamp,
       (1 - (c.embedding <=> (%s::text)::vector))::float8 AS similarity
FROM document_chunks c JOIN documents d ON d.id = c.document_id
WHERE (%s::text IS NULL OR d.source = %s::text)
ORDER BY c.embedding <=> (%s::text)::vector
LIMIT %s
"""


class SearchKnowledgeBaseTool:
    """Searches the indexed archive by meaning."""

    def __init__(
        self, *, embedder: Provider, sources: list[str] | None = None, limit: int = 0
    ) -> None:
        self._embedder = embedder
        self._sources = list(sources or [])
        self._limit = limit if limit > 0 else DEFAULT_SEARCH_LIMIT

    @property
    def name(self) -> str:
        return TOOL_NAME

    @property
    def description(self) -> str:
        return DESCRIPTION

    @property
    def schema(self) -> dict[str, Any]:
        """The source list is interpolated from the configured sources, so the
        model can filter without guessing."""
        sources = ", ".join(self._sources) if self._sources else "jira, notion or gmail"
        return {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": (
                        "What you are looking for, phrased as a question or a description. "
                        "Full sentences work better than keywords."
                    ),
                },
                "source": {
                    "type": "string",
                    "description": (
                        f"Optional: restrict the search to one source ({sources}). "
                        "Omit to search everything."
                    ),
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        }

    def execute(self, args: str) -> ToolResult:
        query, source = self._arguments(args)

        deadline = time.monotonic() + SEARCH_TIMEOUT
        vector = self._embed(query)
        rows = self._search(vector, source, deadline)

        if not rows:
            # An empty index and an unlucky query look identical to the model, so
            # say which this is: "nothing is indexed" is a fact about the system
            # it should stop searching over, while "no match" is a cue to
            # rephrase.
            if self._index_empty(source):
                return ToolResult(content=EMPTY_INDEX, evidence=())
            return ToolResult(
                content=(
                    f'No indexed content matched "{query}". Try different wording, '
                    "or search the live sources directly."
                ),
                evidence=(),
            )

        return ToolResult(
            content=render_results(query, source, rows), evidence=build_evidence(rows)
        )

    # ------------------------------------------------------------ internals --

    def _arguments(self, args: str) -> tuple[str, str]:
        """Argument failures are `InvalidArgumentError`, so the loop does not
        retry them, and are named precisely enough to be corrected in one step."""
        try:
            decoded = json.loads(args.strip() or "{}")
        except ValueError as exc:
            raise InvalidArgumentError(f"{TOOL_NAME}: arguments are not valid JSON") from exc
        if not isinstance(decoded, dict):
            raise InvalidArgumentError(f"{TOOL_NAME}: arguments are not valid JSON")

        raw_query = decoded.get("query")
        query = raw_query.strip() if isinstance(raw_query, str) else ""
        if not query:
            raise InvalidArgumentError(f"{TOOL_NAME}: query must not be empty")

        raw_source = decoded.get("source")
        source = raw_source.strip().lower() if isinstance(raw_source, str) else ""
        if source and self._sources and source not in self._sources:
            raise InvalidArgumentError(
                f'{TOOL_NAME}: unknown source "{source}"; '
                f"use one of {', '.join(self._sources)}, or omit it"
            )
        return query, source

    def _embed(self, query: str) -> list[float]:
        try:
            vectors = self._embedder.embed([query])
        except Exception as exc:
            # Classified, never raw. A tool error reaches tool_calls.error, the
            # transcript, the model and the trace endpoint at once, and the
            # provider's own string formats the request URL and the upstream
            # body.
            logger.warning("rag: knowledge base query embedding failed", exc_info=exc)
            raise RuntimeError(f"{TOOL_NAME}: embed query: {safe_error_message(exc)}") from None
        if len(vectors) != 1 or not vectors[0]:
            raise RuntimeError(f"{TOOL_NAME}: the embedding provider returned no vector")
        return vectors[0]

    def _search(self, vector: list[float], source: str, deadline: float) -> list[dict[str, Any]]:
        rendered = format_vector(vector)
        scope = source or None
        with connection.cursor() as cursor:
            _bound_query(cursor, deadline)
            cursor.execute(_SEARCH_SQL, [rendered, scope, scope, rendered, self._limit])
            columns = [column[0] for column in cursor.description]
            return [dict(zip(columns, row, strict=True)) for row in cursor.fetchall()]

    def _index_empty(self, source: str) -> bool:
        """A failed count returns False. Claiming the index is empty is a claim,
        and one that stops the agent using the tool for the rest of the run — so
        it is only made on a definite answer."""
        from cortex.models import Document

        try:
            rows = Document.objects.all()
            if source:
                rows = rows.filter(source=source)
            return not rows.exists()
        except Exception as exc:
            logger.warning(
                "rag: could not count indexed documents", extra={"source": source}, exc_info=exc
            )
            return False


def _bound_query(cursor: Any, deadline: float) -> None:
    """Spend what is left of the search budget on the query, never less than a
    second — the embedding call has already taken its share."""
    remaining = max(int((deadline - time.monotonic()) * 1000), MIN_QUERY_TIMEOUT_MS)
    cursor.execute("SELECT set_config('statement_timeout', %s, true)", [str(remaining)])


def render_results(query: str, source: str, rows: list[dict[str, Any]]) -> str:
    """One block per chunk, headed by the document it came from.

    The similarity is shown because it is genuinely informative: a top hit at
    0.31 means the query missed and the model should rephrase rather than build
    on it.
    """
    scope = f" in {source}" if source else ""
    parts = [f'{len(rows)} indexed passages matched "{query}"{scope}.\n']

    for position, row in enumerate(rows, start=1):
        title = row["title"] or "(untitled)"
        header = (
            f"\n{position}. [{row['source']} {row['external_id']}] {title} "
            f"(similarity {row['similarity']:.2f}"
        )
        if row["source_timestamp"] is not None:
            header += f", {row['source_timestamp'].strftime('%Y-%m-%d')}"
        parts.append(header + ")\n")
        if row["url"]:
            parts.append(f"   {row['url']}\n")
        parts.append(_indent(row["content"]) + "\n")
    return "".join(parts)


def _indent(text: str) -> str:
    """Shift a chunk's body so it reads as belonging to its heading."""
    return "\n".join(f"   {line}" for line in text.strip().split("\n"))


def build_evidence(rows: list[dict[str, Any]]) -> tuple[EvidenceItem, ...]:
    """One item per document, not per chunk.

    Three passages from the same Notion page are one source; emitting three would
    give the run three citation numbers pointing at the same URL. Rows arrive
    distance-ordered, so the first occurrence is the highest-scoring one and its
    chunk is the passage the answer will actually rest on.
    """
    items: list[EvidenceItem] = []
    seen: set[tuple[str, str]] = set()
    for row in rows:
        key = (row["source"], row["external_id"])
        if key in seen:
            continue
        seen.add(key)
        items.append(
            EvidenceItem(
                source=row["source"],
                external_id=row["external_id"],
                title=row["title"] or "",
                url=row["url"] or "",
                snippet=snippet(row["content"]),
                # None when absent — an absent timestamp is honest, a zero one
                # is not.
                timestamp=row["source_timestamp"],
            )
        )
    return tuple(items)
