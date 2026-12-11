"""Per-user source connections: a user's own Jira, Notion and Gmail credentials, encrypted with
the same AES-256-GCM envelope as their LLM key.
"""

from cortex.connections.service import (
    MODE_NONE,
    SOURCE_GMAIL,
    SOURCE_JIRA,
    SOURCE_NOTION,
    SOURCES,
    ConnectionService,
    GmailCredentials,
    Info,
    JiraCredentials,
    NoConnectionError,
    NotionCredentials,
    build_connection_service,
    gmail_can_send,
    mode,
    valid_source,
    validate_jira_base_url,
)

__all__ = [
    "MODE_NONE",
    "SOURCES",
    "SOURCE_GMAIL",
    "SOURCE_JIRA",
    "SOURCE_NOTION",
    "ConnectionService",
    "GmailCredentials",
    "Info",
    "JiraCredentials",
    "NoConnectionError",
    "NotionCredentials",
    "build_connection_service",
    "gmail_can_send",
    "mode",
    "valid_source",
    "validate_jira_base_url",
]
