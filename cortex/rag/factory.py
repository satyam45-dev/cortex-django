"""Building the configured indexer and its sources.

One seam, so nothing else decides what "the sources" are. Every source is
optional: an indexer must be constructable from any subset of what `.env`
configures, exactly as the tool registry is.
"""

from __future__ import annotations

import logging

from django.conf import settings

from cortex.llm import build_provider
from cortex.rag.chunk import DEFAULT_CHUNK_TOKENS, DEFAULT_OVERLAP_TOKENS
from cortex.rag.indexer import Indexer
from cortex.tools import DocumentSource

logger = logging.getLogger(__name__)


def build_indexer() -> Indexer | None:
    """The process-wide indexer, or None when no source is configured."""
    sources = build_sources()
    if not sources:
        logger.warning("rag: no sources are configured, indexing is unavailable")
        return None
    return Indexer(
        embedder=build_provider(),
        sources=sources,
        max_documents=int(settings.INDEX_MAX_DOCUMENTS),
        chunk_tokens=DEFAULT_CHUNK_TOKENS,
        # Wired explicitly: zero means "no overlap", so a forgotten field is a
        # silent behaviour change rather than the documented default.
        overlap_tokens=DEFAULT_OVERLAP_TOKENS,
    )


def demo_source_names() -> list[str]:
    """The sources this deployment indexes, which is also the demo workspace's
    source list — the index is a crawl of exactly that workspace.

    Read from the configured flags rather than by constructing every client: the
    API asks this on ordinary requests, and building a Gmail client reads a token
    off disk.
    """
    configured = {
        "jira": bool(settings.DEMO_JIRA),
        "notion": bool(settings.DEMO_NOTION),
        "gmail": bool(settings.DEMO_GMAIL),
    }
    return sorted(name for name, present in configured.items() if present)


def build_sources() -> list[DocumentSource]:
    """The crawlable demo systems, imported lazily so a process that never
    indexes does not pull every upstream client into its import graph."""
    sources: list[DocumentSource] = []

    if settings.JIRA_BASE_URL and settings.JIRA_EMAIL and settings.JIRA_API_TOKEN:
        from cortex.tools.jira import JiraClient
        from cortex.tools.jira.index import JiraSource

        sources.append(
            JiraSource(
                JiraClient(
                    base_url=str(settings.JIRA_BASE_URL),
                    email=str(settings.JIRA_EMAIL),
                    api_token=str(settings.JIRA_API_TOKEN),
                ),
                limit=int(settings.INDEX_MAX_DOCUMENTS),
                projects=list(settings.JIRA_PROJECTS),
            )
        )

    if settings.NOTION_TOKEN:
        from cortex.tools.notion import NotionClient
        from cortex.tools.notion.index import NotionSource

        sources.append(
            NotionSource(
                NotionClient(token=str(settings.NOTION_TOKEN)),
                limit=int(settings.INDEX_MAX_DOCUMENTS),
            )
        )

    if settings.GMAIL_CREDENTIALS_JSON and settings.GMAIL_TOKEN_PATH:
        from cortex.tools.gmail import (
            GmailClient,
            TokenSource,
            load_credentials,
            load_token,
        )
        from cortex.tools.gmail.index import GmailSource

        token_path = str(settings.GMAIL_TOKEN_PATH)
        sources.append(
            GmailSource(
                GmailClient(
                    token_source=TokenSource(
                        credentials=load_credentials(str(settings.GMAIL_CREDENTIALS_JSON)),
                        token=load_token(token_path),
                        token_path=token_path,
                    ),
                    query_scope=str(settings.GMAIL_QUERY_SCOPE),
                ),
                limit=int(settings.INDEX_MAX_DOCUMENTS),
            )
        )

    return sources
