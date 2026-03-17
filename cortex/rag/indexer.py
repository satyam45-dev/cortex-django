"""The indexing pipeline: fetch everything, decide what actually changed, embed
only that, then write.

Ports `internal/rag/indexer.go`. Each step earns its place.

Re-indexing is meant to be cheap and frequent, so the content hash is checked
before anything is embedded — embedding is the only part of this that costs
money, and on a second run over unchanged data the answer is zero API calls.

Embedding happens outside any transaction and in batches across documents: a
transaction held open across a network call pins a pool connection for the length
of the crawl, and one request per chunk turns a 400-document index into thousands
of round trips.

The write is one transaction per document, and it stores the content hash in the
same transaction that replaces the chunks. That ordering is the important part:
hash first and chunks second would let a failure halfway through leave a document
marked current with no chunks behind it, and every later run would skip it — a
document silently missing from the index forever.
"""

from __future__ import annotations

import hashlib
import logging
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from dataclasses import dataclass, field
from functools import partial

from django.db import connection, transaction

from cortex.llm import Provider, safe_error_message
from cortex.models import Document as DocumentRow
from cortex.models import DocumentChunk
from cortex.rag.chunk import DEFAULT_CHUNK_TOKENS, DEFAULT_OVERLAP_TOKENS, Chunk, chunk_text
from cortex.tools import Document, DocumentSource

logger = logging.getLogger(__name__)

# The practical ceiling for the OpenAI embeddings endpoint: larger batches start
# bumping the per-request token limit on real documents, smaller ones pay the
# round trip more often than they need to.
DEFAULT_EMBED_BATCH = 100
EMBED_TIMEOUT = 60.0
WRITE_TIMEOUT_MS = 30_000


class UnknownSourceError(Exception):
    """A request to index a source that is not registered.

    Its own class rather than a string match, so the task layer can tell a
    permanent failure (this name will never be valid) from a transient one (Jira
    returned a 503) and skip the retry.
    """


class IndexingError(Exception):
    """A crawl that could not finish. Its message is already safe to store."""


@dataclass
class IndexStats:
    """What one indexing run did."""

    source: str
    fetched: int = 0
    changed: int = 0
    unchanged: int = 0
    chunks: int = 0
    embedded: int = 0


@dataclass
class _Pending:
    """A document whose content changed, with its chunks and their vectors."""

    document: Document
    content_hash: str
    chunks: list[Chunk]
    vectors: list[list[float]] = field(default_factory=list)


def content_hash(document: Document) -> str:
    """The idempotence key.

    Title and URL are hashed alongside the body because both are rendered in
    citations — a page renamed with its text untouched has to be re-stored even
    though its chunks would embed identically. The NUL separator exists so that
    moving text between the title and the body cannot produce the same digest.
    """
    digest = hashlib.sha256()
    for part in (document.title, document.url, document.content):
        digest.update(part.encode())
        digest.update(b"\0")
    return digest.hexdigest()


class Indexer:
    """Builds and refreshes the vector index."""

    def __init__(
        self,
        *,
        embedder: Provider,
        sources: Sequence[DocumentSource],
        max_documents: int,
        chunk_tokens: int,
        overlap_tokens: int,
        embed_batch: int = DEFAULT_EMBED_BATCH,
    ) -> None:
        """`overlap_tokens=0` means "no overlap", not "the default" — only a
        negative value falls back. Zero is a coherent request, but it does mean a
        caller who forgets the field gets no overlap, so wire it explicitly."""
        self._embedder = embedder
        self._sources: dict[str, DocumentSource] = {}
        for source in sources:
            name = source.name()
            if not name:
                raise ValueError("rag: a source has an empty name")
            if name in self._sources:
                raise ValueError(f"rag: duplicate source {name!r}")
            self._sources[name] = source

        self._max_documents = max_documents
        self._chunk_tokens = chunk_tokens if chunk_tokens > 0 else DEFAULT_CHUNK_TOKENS
        self._overlap_tokens = overlap_tokens if overlap_tokens >= 0 else DEFAULT_OVERLAP_TOKENS
        self._embed_batch = embed_batch if embed_batch > 0 else DEFAULT_EMBED_BATCH

    def sources(self) -> list[str]:
        return sorted(self._sources)

    def has(self, name: str) -> bool:
        return name in self._sources

    def index_source(self, name: str) -> IndexStats:
        """Crawl one source and refresh its documents and chunks."""
        source = self._sources.get(name)
        if source is None:
            raise UnknownSourceError(
                f"rag: unknown source {name!r} (have {', '.join(self.sources())})"
            )

        stats = IndexStats(source=name)
        started = time.monotonic()

        documents = source.fetch_all()
        if 0 < self._max_documents < len(documents):
            logger.warning(
                "rag: source returned more documents than the cap allows",
                extra={"source": name, "fetched": len(documents), "cap": self._max_documents},
            )
            documents = documents[: self._max_documents]
        stats.fetched = len(documents)

        pending, unchanged = self._select_changed(name, documents)
        stats.unchanged = unchanged
        stats.changed = len(pending)
        if not pending:
            logger.info(
                "rag: index is up to date",
                extra={"source": name, "documents": stats.fetched},
            )
            return stats

        stats.chunks = sum(len(item.chunks) for item in pending)
        self._embed_all(pending)
        stats.embedded = stats.chunks

        for item in pending:
            self._write(item)

        logger.info(
            "rag: indexed source",
            extra={
                "source": name,
                "fetched": stats.fetched,
                "changed": stats.changed,
                "unchanged": stats.unchanged,
                "chunks": stats.chunks,
                "elapsed_ms": int((time.monotonic() - started) * 1000),
            },
        )
        return stats

    # ------------------------------------------------------------ internals --

    def _select_changed(
        self, source: str, documents: Sequence[Document]
    ) -> tuple[list[_Pending], int]:
        """Partition the crawl into documents needing re-embedding and documents
        whose stored hash already matches."""
        pending: list[_Pending] = []
        unchanged = 0
        seen: set[str] = set()

        for document in documents:
            external_id = document.external_id.strip()
            if not external_id:
                logger.warning(
                    "rag: skipping a document with no external id",
                    extra={"source": source, "title": document.title},
                )
                continue
            if external_id in seen:
                # The second upsert would overwrite the first and leave orphaned
                # chunks behind; dropping it is the honest reading of "one row
                # per (source, external_id)".
                logger.warning(
                    "rag: source returned a duplicate document id",
                    extra={"source": source, "external_id": external_id},
                )
                continue
            seen.add(external_id)

            digest = content_hash(document)
            stored = (
                DocumentRow.objects.filter(source=document.source, external_id=external_id)
                .values_list("content_hash", flat=True)
                .first()
            )
            if stored == digest:
                unchanged += 1
                continue

            # Zero chunks is not a skip: a Notion page with a title and no body
            # is a real thing to cite, so it takes the same write path.
            chunks = chunk_text(document.content, self._chunk_tokens, self._overlap_tokens)
            pending.append(_Pending(document=document, content_hash=digest, chunks=chunks))

        return pending, unchanged

    def _embed_all(self, pending: Sequence[_Pending]) -> None:
        """Fill in the vectors for every pending chunk, batching across documents
        so a corpus of small documents does not pay one request each."""
        texts: list[str] = []
        slots: list[tuple[int, int]] = []
        for d, item in enumerate(pending):
            item.vectors = [[] for _ in item.chunks]
            for c, chunk in enumerate(item.chunks):
                texts.append(chunk.content)
                slots.append((d, c))
        if not texts:
            return

        for start in range(0, len(texts), self._embed_batch):
            end = min(start + self._embed_batch, len(texts))
            batch = texts[start:end]
            try:
                vectors = _bounded(partial(self._embedder.embed, batch), EMBED_TIMEOUT)
            except Exception as exc:
                # Classified rather than wrapped: this message is stored on the
                # task and logged, and the raw provider error formats the request
                # URL and the upstream body.
                logger.warning(
                    "rag: embedding batch failed",
                    extra={"start": start, "end": end},
                    exc_info=exc,
                )
                raise IndexingError(
                    f"embed chunks {start}-{end}: {safe_error_message(exc)}"
                ) from None
            if len(vectors) != end - start:
                raise IndexingError(
                    f"embed chunks {start}-{end}: got {len(vectors)} vectors "
                    f"for {end - start} inputs"
                )
            for offset, vector in enumerate(vectors):
                document_index, chunk_index = slots[start + offset]
                pending[document_index].vectors[chunk_index] = vector

    def _write(self, item: _Pending) -> None:
        """Upsert one document and replace its chunks, in a single transaction."""
        document = item.document
        with transaction.atomic():
            _bound_write()
            row, _ = DocumentRow.objects.update_or_create(
                source=document.source,
                external_id=document.external_id.strip(),
                defaults={
                    "title": document.title,
                    "url": document.url,
                    "content": document.content,
                    "metadata": document.metadata or {},
                    "content_hash": item.content_hash,
                    "source_timestamp": document.timestamp,
                },
            )
            # Replace rather than reconcile: chunk boundaries move when the
            # content changes, so chunk 3 of the old text and chunk 3 of the new
            # one are not the same passage.
            DocumentChunk.objects.filter(document=row).delete()
            for index, chunk in enumerate(item.chunks):
                vector = item.vectors[index]
                if not vector:
                    raise IndexingError(f"chunk {index} of {document.external_id} has no embedding")
                DocumentChunk.objects.create(
                    document=row,
                    chunk_index=chunk.index,
                    content=chunk.content,
                    embedding=vector,
                )


def _bound_write() -> None:
    """Bound the per-document write-back, so a stalled statement cannot hold a
    transaction open for the rest of the crawl."""
    with connection.cursor() as cursor:
        cursor.execute("SELECT set_config('statement_timeout', %s, true)", [str(WRITE_TIMEOUT_MS)])


def _bounded[T](work: Callable[[], T], timeout: float) -> T:
    """Run `work` on its own thread so the wait is bounded.

    Python has no cancellation, so an abandoned call keeps running; the client's
    own request timeout is what eventually stops it.
    """
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cortex-index")
    try:
        return executor.submit(work).result(timeout=timeout)
    except FutureTimeoutError as exc:
        raise TimeoutError(f"did not complete within {timeout:.0f}s") from exc
    finally:
        executor.shutdown(wait=False, cancel_futures=True)
