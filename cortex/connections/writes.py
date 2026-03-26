"""Per-source write enablement, and the two registries built from one
connection's clients.

The structural guarantee this module exists to provide: a run whose owner has
not explicitly enabled writes for a source has **no write tool in its registry at
all**. Not a disabled one, not one that refuses — absent. The model cannot name a
tool that is not in its tool list, so there is no prompt, however crafted, that
produces a proposal against an account that never opted in.

Demo mode gets the same guarantee by a different route: a demo-mode run is handed
the shared demo registry, assembled from read tools only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from cortex.tools import Tool
from cortex.tools.gmail import new_tools as gmail_tools
from cortex.tools.gmail.writers import new_writers as gmail_writers
from cortex.tools.gmail.writetools import WriteConfig
from cortex.tools.gmail.writetools import new_write_tools as gmail_write_tools
from cortex.tools.jira import new_tools as jira_tools
from cortex.tools.jira.writers import new_writers as jira_writers
from cortex.tools.jira.writetools import new_write_tools as jira_write_tools
from cortex.tools.notion import new_tools as notion_tools
from cortex.tools.notion.writers import new_writers as notion_writers
from cortex.tools.notion.writetools import new_write_tools as notion_write_tools
from cortex.tools.write import Writer

SOURCE_JIRA = "jira"
SOURCE_NOTION = "notion"
SOURCE_GMAIL = "gmail"


class WritesUnavailable(Exception):
    """This source cannot have writes enabled as things stand, with a message
    written for the person reading it."""


@dataclass
class SourceClients:
    """One connection's constructed client, plus what the registries need."""

    source: str
    client: Any
    # The mailbox mail would be sent from, from the connection's stored
    # identity. It appears in the proposal payload and the approval copy, so a
    # person always knows whose name is on the message.
    gmail_sender: str = ""
    # The connection's own flag, already reduced by any source-specific
    # precondition: a Gmail token without the send scope arrives here as False.
    writes_enabled: bool = False
    allowed_domains: tuple[str, ...] = field(default_factory=tuple)

    def tools(self) -> list[Tool]:
        """The read tools always; the write tools only with writes enabled."""
        if self.source == SOURCE_JIRA:
            built = list(jira_tools(self.client))
            return built + jira_write_tools(self.client) if self.writes_enabled else built
        if self.source == SOURCE_NOTION:
            built = list(notion_tools(self.client))
            return built + notion_write_tools(self.client) if self.writes_enabled else built
        if self.source == SOURCE_GMAIL:
            built = list(gmail_tools(self.client))
            if not self.writes_enabled:
                return built
            return built + gmail_write_tools(self.client, self.write_config())
        return []

    def writers(self) -> list[Writer]:
        """The executors for approved actions, or nothing with writes disabled.

        The same flag gates both halves on purpose: a connection whose writes
        were switched off after an approval cannot execute it — the executor is
        simply not there — and the write task reports that as a failed action.
        Revoking permission has to mean revoking it.
        """
        if not self.writes_enabled:
            return []
        if self.source == SOURCE_JIRA:
            return jira_writers(self.client)
        if self.source == SOURCE_NOTION:
            return notion_writers(self.client)
        if self.source == SOURCE_GMAIL:
            return gmail_writers(self.client, self.write_config())
        return []

    def write_config(self) -> WriteConfig:
        """Shared by the send tool and its writer so both enforce the same
        sender and the same allowlist."""
        return WriteConfig(sender=self.gmail_sender, allowed_domains=self.allowed_domains)
