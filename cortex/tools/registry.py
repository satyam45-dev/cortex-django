"""The demo-workspace tool registry.

Every source is optional: a registry must be constructable from any subset of
what `.env` configures, so a site with only Jira still runs. The loop is handed
a `Registry` and never a writer — that is what makes "the loop never performs a
side effect" structural rather than a convention.
"""

from __future__ import annotations

import logging

from django.conf import settings

from cortex.tools.base import Registry, Tool

logger = logging.getLogger(__name__)


def build_demo_registry() -> Registry:
    """Build the read-only demo registry from settings."""
    tools: list[Tool] = []
    tools.extend(_jira_tools())
    tools.extend(_notion_tools())
    tools.extend(_gmail_tools())
    tools.extend(_knowledge_base_tools())
    logger.info("demo tool registry built", extra={"tools": len(tools)})
    return Registry(*tools)


def _knowledge_base_tools() -> list[Tool]:
    """Registered only here: the indexed corpus IS the demo workspace, and
    offering it to a user answering from their own Jira would let demo content
    into an answer about their real data."""
    from cortex.llm import build_provider
    from cortex.rag.factory import build_sources
    from cortex.rag.search import SearchKnowledgeBaseTool

    sources = sorted(source.name() for source in build_sources())
    if not sources:
        return []
    return [SearchKnowledgeBaseTool(embedder=build_provider(), sources=sources)]


def _jira_tools() -> list[Tool]:
    if not (settings.JIRA_BASE_URL and settings.JIRA_EMAIL and settings.JIRA_API_TOKEN):
        return []
    from cortex.tools.jira import JiraClient, new_tools

    return new_tools(
        JiraClient(
            base_url=str(settings.JIRA_BASE_URL),
            email=str(settings.JIRA_EMAIL),
            api_token=str(settings.JIRA_API_TOKEN),
        )
    )


def _notion_tools() -> list[Tool]:
    if not settings.NOTION_TOKEN:
        return []
    from cortex.tools.notion import NotionClient, new_tools

    return new_tools(NotionClient(token=str(settings.NOTION_TOKEN)))


def _gmail_tools() -> list[Tool]:
    """The demo mailbox is a real person's, so the agent's client is always
    scoped; `allow_unscoped` is never passed here."""
    if not (settings.GMAIL_CREDENTIALS_JSON and settings.GMAIL_TOKEN_PATH):
        return []
    from cortex.tools.gmail import (
        GmailClient,
        TokenSource,
        load_credentials,
        load_token,
        new_tools,
    )

    token_path = str(settings.GMAIL_TOKEN_PATH)
    source = TokenSource(
        credentials=load_credentials(str(settings.GMAIL_CREDENTIALS_JSON)),
        token=load_token(token_path),
        token_path=token_path,
    )
    return new_tools(GmailClient(token_source=source, query_scope=str(settings.GMAIL_QUERY_SCOPE)))
