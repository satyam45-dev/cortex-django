"""The Jira indexing crawl.

Ports `internal/tools/jira/index.go`. It lives here, not in `cortex.rag`, so it
can reuse the same search and comment fetch the tools use: the indexed copy of an
issue is built from the same fields and the same ADF flattening the live tool
returns, which is what stops the archive and the live read from disagreeing about
what a ticket says.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from cortex.tools.base import Document
from cortex.tools.jira.adf import adf_to_text
from cortex.tools.jira.client import (
    INDEX_MAX_ISSUES,
    ISSUE_FIELD_SET,
    SEARCH_PAGE_SIZE,
    SOURCE_JIRA,
    JiraClient,
    display,
    field_text,
    format_date,
    list_of_dicts,
    named,
    parse_jira_time,
    sub_object,
)

logger = logging.getLogger(__name__)

PROJECT_KEY_PATTERN = re.compile(r"^[A-Z][A-Z0-9]{1,9}$")

# Most-recently-updated first, so a crawl cut off by the cap keeps the live end
# of the project rather than its archive. This is only the ORDER BY half: a JQL
# query that is nothing but a sort is rejected outright by Atlassian
# ("Unbounded JQL queries are not allowed here"), so `_build_jql` supplies the
# restriction.
INDEX_ORDER = "ORDER BY updated DESC"


class JiraSource:
    """Adapts a `JiraClient` to the indexing pipeline."""

    def __init__(
        self, client: JiraClient, limit: int = 0, projects: list[str] | None = None
    ) -> None:
        """`projects` scopes the crawl to those keys. Empty means every visible
        project, discovered at crawl time — narrowing it is how an unrelated
        project is kept out of the vector store."""
        self._client = client
        self._limit = limit if limit > 0 else INDEX_MAX_ISSUES
        self._projects = list(projects or [])

    def name(self) -> str:
        return SOURCE_JIRA

    def fetch_all(self) -> list[Document]:
        """Crawl issues and fold each one's comment thread into its document.

        One document per issue, comments included, rather than one per comment. A
        comment is rarely self-contained — "agreed, let's push to the 14th" means
        nothing without the ticket it is on — so embedding them separately
        produces chunks that retrieve well and explain nothing.
        """
        issues = self._search_for_index(self._build_jql())

        documents: list[Document] = []
        for issue in issues:
            key = field_text(issue, "key")
            fields = sub_object(issue, "fields")
            try:
                comments, _ = self._client.fetch_comments(key)
            except Exception as exc:
                # One unreadable thread must not cost the crawl: the issue is
                # still worth indexing, and the next run picks the comments up.
                logger.warning(
                    "jira: indexing an issue without its comments",
                    extra={"issue": key, "error": str(exc)},
                )
                comments = []

            documents.append(
                Document(
                    source=SOURCE_JIRA,
                    external_id=key,
                    title=f"{key} {field_text(fields, 'summary')}",
                    url=self._client.browse_url(key),
                    content=render_issue_document(key, fields, comments),
                    metadata={
                        "status": named(fields, "status", "unknown"),
                        "assignee": display(fields, "assignee", "unassigned"),
                        "type": named(fields, "issuetype", "unknown"),
                        "labels": fields.get("labels") or [],
                        "due_date": field_text(fields, "duedate"),
                        "comments": len(comments),
                    },
                    timestamp=parse_jira_time(field_text(fields, "updated")),
                )
            )
        return documents

    def _build_jql(self) -> str:
        """The crawl query.

        The restriction is a project list rather than a date window. Both satisfy
        Atlassian's "unbounded query" rule, but a project list says what it means,
        where `updated >= -520w` silently starts dropping issues the day the data
        outlives the window.
        """
        keys = self._projects
        if not keys:
            keys = [field_text(project, "key") for project in self._client.list_projects()]

        # Keys are interpolated into JQL, so they are validated rather than
        # escaped. A configured key comes from a human editing .env and a
        # discovered one from the API, but neither is a reason to build a query
        # out of unchecked input.
        valid: list[str] = []
        for key in keys:
            normalized = key.strip().upper()
            if not normalized:
                continue
            if not PROJECT_KEY_PATTERN.match(normalized):
                logger.warning(
                    "jira: skipping an invalid project key for the index crawl",
                    extra={"key": key},
                )
                continue
            valid.append(normalized)

        if not valid:
            # Better than an unbounded query, which the API rejects anyway: this
            # names the real problem — the account sees no projects, or every
            # configured key was malformed.
            raise ValueError(
                f"jira: no valid projects to index (configured: {len(self._projects)})"
            )
        return f"project IN ({', '.join(valid)}) {INDEX_ORDER}"

    def _search_for_index(self, jql: str) -> list[dict[str, Any]]:
        """The crawl query with the wider field set.

        `search_issues` is not reused: it requests the compact search fields,
        which omit the description — the single most valuable thing to index.
        """
        collected: list[dict[str, Any]] = []
        page_token = ""

        while len(collected) < self._limit:
            params: dict[str, Any] = {
                "jql": jql,
                "fields": ISSUE_FIELD_SET,
                "maxResults": min(self._limit - len(collected), SEARCH_PAGE_SIZE),
            }
            if page_token:
                params["nextPageToken"] = page_token

            payload = self._client.get("/rest/api/3/search/jql", params)
            issues = list_of_dicts(payload, "issues")
            collected.extend(issues)

            next_token = field_text(payload, "nextPageToken")
            is_last = bool(payload.get("isLast")) if isinstance(payload, dict) else True
            if not next_token or is_last or not issues:
                break
            page_token = next_token

        return collected[: self._limit]


def render_issue_document(key: str, fields: dict[str, Any], comments: list[dict[str, Any]]) -> str:
    """Flatten an issue and its thread into indexable text.

    The header carries the structured fields as prose rather than as a table:
    they are embedded along with everything else, and "Status: Blocked" retrieves
    for a question about blocked work in a way a bare column value does not.
    """
    parts = [
        f"# {key}: {field_text(fields, 'summary')}\n",
        f"Project: {named(fields, 'project', 'unknown')}. "
        f"Type: {named(fields, 'issuetype', 'unknown')}. "
        f"Status: {named(fields, 'status', 'unknown')}. "
        f"Priority: {named(fields, 'priority', 'none')}.",
        f"Assignee: {display(fields, 'assignee', 'unassigned')}. "
        f"Reporter: {display(fields, 'reporter', 'unknown')}. "
        f"Due: {format_date(field_text(fields, 'duedate'))}. "
        f"Updated: {format_date(field_text(fields, 'updated'))}.",
    ]
    labels = fields.get("labels")
    if isinstance(labels, list) and labels:
        parts.append(f"Labels: {', '.join(str(label) for label in labels)}.")
    parent = sub_object(fields, "parent")
    if parent:
        parent_key = field_text(parent, "key")
        if parent_key:
            parts.append(
                f"Parent: {parent_key} {field_text(sub_object(parent, 'fields'), 'summary')}."
            )

    description = adf_to_text(fields.get("description"))
    if description.strip():
        parts.append(f"\n## Description\n\n{description}")

    rendered = [line for line in _comment_lines(comments)]
    if rendered:
        parts.append("\n## Comments")
        parts.extend(rendered)

    return "\n".join(parts)


def _comment_lines(comments: list[dict[str, Any]]) -> list[str]:
    """A blank line before each comment, so the chunker's paragraph preference
    splits between comments rather than through one."""
    lines: list[str] = []
    for comment in comments:
        body = adf_to_text(comment.get("body")).strip()
        if not body:
            continue
        author = display(comment, "author", "unknown")
        lines.append(f"\n{format_date(field_text(comment, 'created'))} — {author}:\n{body}")
    return lines
