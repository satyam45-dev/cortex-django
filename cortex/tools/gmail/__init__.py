"""Gmail: a scoped REST client, its OAuth token source, and the two read tools.

Gmail is the source of record for anything that arrived from outside the
company — a slipped delivery date, an escalation, a contract change — and for
the date it arrived on, which is usually the fact a timeline turns on.
"""

from cortex.tools.gmail.client import (
    API_BASE_URL,
    DEFAULT_MIN_INTERVAL,
    INDEX_MAX_MESSAGES,
    LIST_PAGE_SIZE,
    PROFILE_PATH,
    GmailAPIError,
    GmailClient,
    parens_balanced,
    web_url,
)
from cortex.tools.gmail.mime import MAX_BODY_CHARS, Message, extract_body, strip_html
from cortex.tools.gmail.oauth import (
    REFRESH_SKEW,
    SCOPE_INSERT,
    SCOPE_LABELS,
    SCOPE_READONLY,
    SCOPE_SEND,
    Credentials,
    OAuthError,
    Token,
    TokenProvider,
    TokenSource,
    load_credentials,
    load_token,
    save_token,
)
from cortex.tools.gmail.tools import (
    DEFAULT_SEARCH_RESULTS,
    MAX_SEARCH_RESULTS,
    SOURCE_GMAIL,
    GmailGetMessageTool,
    GmailSearchTool,
    new_tools,
)

__all__ = [
    "API_BASE_URL",
    "DEFAULT_MIN_INTERVAL",
    "DEFAULT_SEARCH_RESULTS",
    "INDEX_MAX_MESSAGES",
    "LIST_PAGE_SIZE",
    "MAX_BODY_CHARS",
    "MAX_SEARCH_RESULTS",
    "PROFILE_PATH",
    "REFRESH_SKEW",
    "SCOPE_INSERT",
    "SCOPE_LABELS",
    "SCOPE_READONLY",
    "SCOPE_SEND",
    "SOURCE_GMAIL",
    "Credentials",
    "GmailAPIError",
    "GmailClient",
    "GmailGetMessageTool",
    "GmailSearchTool",
    "Message",
    "OAuthError",
    "Token",
    "TokenProvider",
    "TokenSource",
    "extract_body",
    "load_credentials",
    "load_token",
    "new_tools",
    "parens_balanced",
    "save_token",
    "strip_html",
    "web_url",
]
