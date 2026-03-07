"""The five read-only Jira tools.

Read-only is the boundary: the agent gets search and retrieval, never
create/update/delete, so no question a user asks can mutate Jira. Every result
is compacted to the fields listed here — content is re-charged on each later
iteration of the loop — and carries one evidence row per citable item.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from typing import Any

from cortex.tools.base import EvidenceItem, InvalidArgumentError, Tool, ToolResult, snippet
from cortex.tools.jira.adf import adf_to_text
from cortex.tools.jira.client import (
    DEFAULT_SEARCH_RESULTS,
    MAX_SEARCH_RESULTS,
    SOURCE_JIRA,
    JiraClient,
    display,
    field_text,
    format_date,
    list_of_dicts,
    named,
    normalize_issue_key,
    parse_jira_time,
    sub_object,
)

logger = logging.getLogger(__name__)

# Jira's changelog display strings use a different form from its JSON fields.
_CHANGELOG_DATE_LAYOUTS = ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d")

_NO_PROJECTS = (
    "This Jira site has no projects visible to Cortex. Any issue search will "
    "return nothing, and that says nothing about whether the work exists."
)

# An empty search reads like an answer ("there are none") when far more often
# the query assumed something that does not exist, so it says what zero results
# does and does not prove, and names the ways out.
_NO_MATCHES = (
    "No issues matched the JQL query: {jql}\n\n"
    "Note: this does not establish that no such issues exist. Two causes are far more "
    "likely than absence.\n"
    "1. The project key does not exist. Jira answers an unknown key with zero results "
    "rather than an error, so a key guessed from the wording of a question looks "
    "exactly like an empty project. If this query named a project, call "
    "jira_list_projects and check the key is real before drawing any conclusion.\n"
    "2. The query filtered on a value this project does not use — a status that is not "
    "in its workflow, or a differently-spelled label.\n"
    "Either way, broaden before concluding: drop the most specific clause, or search "
    'text with the ~ operator (e.g. summary ~ "blocked" OR description ~ "blocked").'
)


def new_tools(client: JiraClient) -> list[Tool]:
    """The Jira tool set backed by one site's client."""
    return [
        ListProjectsTool(client),
        SearchIssuesTool(client),
        GetIssueTool(client),
        GetIssueHistoryTool(client),
        GetCommentsTool(client),
    ]


class ListProjectsTool:
    """Exists because a guessed project key is unrecoverable: Jira answers an
    unknown key with zero results, which is indistinguishable from no matches."""

    def __init__(self, client: JiraClient) -> None:
        self._client = client

    @property
    def name(self) -> str:
        return "jira_list_projects"

    @property
    def description(self) -> str:
        return (
            "List the Jira projects that exist, with their keys and names. Call this FIRST when a "
            "question names a system, product, or area of work rather than a project key — a key "
            "guessed from the wording of a question almost never exists, and JQL answers an "
            "unknown key with zero results rather than an error, which is indistinguishable from "
            "there being no such issues. One cheap call establishes what you are actually "
            "searching."
        )

    @property
    def schema(self) -> dict[str, Any]:
        return {"type": "object", "properties": {}, "required": []}

    def execute(self, args: str) -> ToolResult:
        projects = self._client.list_projects()
        if not projects:
            logger.info("jira list_projects empty", extra={"source": SOURCE_JIRA})
            return ToolResult(content=_NO_PROJECTS, evidence=())

        parts = [f"{len(projects)} Jira project(s):\n"]
        evidence: list[EvidenceItem] = []
        for project in projects:
            key = field_text(project, "key")
            title = field_text(project, "name")
            line = f"{key} — {title}"
            parts.append(line + "\n")
            evidence.append(
                EvidenceItem(
                    source=SOURCE_JIRA,
                    external_id=key,
                    title=title,
                    url=self._client.browse_url(key),
                    snippet=snippet(line),
                )
            )
        first_key = field_text(projects[0], "key")
        parts.append(f"Use one of these keys in JQL, e.g. `project = {first_key}`.")
        return ToolResult(content="".join(parts), evidence=tuple(evidence))


class SearchIssuesTool:
    def __init__(self, client: JiraClient) -> None:
        self._client = client

    @property
    def name(self) -> str:
        return "jira_search_issues"

    @property
    def description(self) -> str:
        return (
            "Search Jira issues with a JQL query. Use this to find issues by project, status, "
            "assignee, label, or date, e.g. `project = ATLAS AND status = Blocked ORDER BY "
            "updated DESC`. Returns one compact line per issue (key, status, summary, assignee, "
            "due date, last update). Call jira_get_issue for an issue's full description."
        )

    @property
    def schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "jql": {
                    "type": "string",
                    "description": (
                        "A JQL query, e.g. project = ATLAS AND status = Blocked "
                        "ORDER BY updated DESC"
                    ),
                },
                "max_results": {
                    "type": "integer",
                    "description": "Maximum issues to return (1-50, default 25)",
                    "minimum": 1,
                    "maximum": 50,
                },
            },
            "required": ["jql"],
        }

    def execute(self, args: str) -> ToolResult:
        values = _decode(args)
        jql = _string_arg(values, "jql").strip()
        if not jql:
            # Schema validation cannot express minLength, so a whitespace-only
            # jql arrives here; re-running it would just burn latency.
            raise InvalidArgumentError("jql must not be empty")
        limit = _limit(values.get("max_results"))

        issues = self._client.search_issues(jql, limit)
        if not issues:
            logger.info("jira search empty", extra={"source": SOURCE_JIRA, "limit": limit})
            return ToolResult(content=_NO_MATCHES.format(jql=jql), evidence=())

        parts = [f"{len(issues)} issue(s) matching `{jql}`:\n"]
        evidence: list[EvidenceItem] = []
        for issue in issues:
            fields = sub_object(issue, "fields")
            line = _issue_line(issue, fields)
            parts.append(line + "\n")
            evidence.append(
                EvidenceItem(
                    source=SOURCE_JIRA,
                    external_id=field_text(issue, "key"),
                    title=field_text(fields, "summary"),
                    url=self._client.browse_url(field_text(issue, "key")),
                    snippet=snippet(line),
                    timestamp=parse_jira_time(field_text(fields, "updated")),
                )
            )
        if len(issues) == limit:
            # Without this the model cannot tell a complete answer from a
            # truncated one, and "there are 25 blocked issues" is a fabrication.
            parts.append(f"(result limit of {limit} reached — there may be more matches)\n")

        return ToolResult(content="".join(parts).rstrip("\n"), evidence=tuple(evidence))


class GetIssueTool:
    def __init__(self, client: JiraClient) -> None:
        self._client = client

    @property
    def name(self) -> str:
        return "jira_get_issue"

    @property
    def description(self) -> str:
        return (
            "Fetch one Jira issue by key (e.g. ATLAS-145): status, assignee, reporter, priority, "
            "type, labels, parent, created/updated/due dates, and the full description text. "
            "Use jira_get_comments for the discussion and jira_get_issue_history for what changed."
        )

    @property
    def schema(self) -> dict[str, Any]:
        return _issue_key_schema("The issue key to fetch, e.g. ATLAS-145")

    def execute(self, args: str) -> ToolResult:
        key = _decode_issue_key(args)
        issue = self._client.get_issue(key)
        fields = sub_object(issue, "fields")
        summary = field_text(fields, "summary")

        lines = [f"{field_text(issue, 'key', key)} — {summary}"]
        project = sub_object(fields, "project")
        if project:
            lines.append(f"project: {field_text(project, 'key')} ({field_text(project, 'name')})")
        lines.append(
            f"type: {named(fields, 'issuetype', 'unknown')} | "
            f"status: {named(fields, 'status', 'unknown')} | "
            f"priority: {named(fields, 'priority', 'none')} | "
            f"resolution: {named(fields, 'resolution', 'unresolved')}"
        )
        lines.append(
            f"assignee: {display(fields, 'assignee', 'unassigned')} | "
            f"reporter: {display(fields, 'reporter', 'unknown')}"
        )
        lines.append(
            f"created: {format_date(field_text(fields, 'created'))} | "
            f"updated: {format_date(field_text(fields, 'updated'))} | "
            f"due: {format_date(field_text(fields, 'duedate'))}"
        )
        labels = [item for item in fields.get("labels") or [] if isinstance(item, str)]
        if labels:
            lines.append(f"labels: {', '.join(labels)}")
        parent_key = field_text(sub_object(fields, "parent"), "key")
        if parent_key:
            parent_summary = field_text(
                sub_object(sub_object(fields, "parent"), "fields"), "summary"
            )
            lines.append(f"parent: {parent_key} — {parent_summary}")

        description = adf_to_text(fields.get("description"))
        body = "\n".join(lines) + "\n"
        body += "\ndescription:\n" + description if description else "\ndescription: (empty)"

        return ToolResult(
            content=body,
            evidence=(
                EvidenceItem(
                    source=SOURCE_JIRA,
                    external_id=field_text(issue, "key", key),
                    title=summary,
                    url=self._client.browse_url(field_text(issue, "key", key)),
                    snippet=snippet(description or summary),
                    timestamp=parse_jira_time(field_text(fields, "updated")),
                ),
            ),
        )


class GetIssueHistoryTool:
    def __init__(self, client: JiraClient) -> None:
        self._client = client

    @property
    def name(self) -> str:
        return "jira_get_issue_history"

    @property
    def description(self) -> str:
        return (
            "Fetch the changelog for one Jira issue: every field change with its old value, new "
            "value, author, and date. This is the only place deadline changes, status "
            "transitions, and reassignments are recorded — use it to answer what changed, when, "
            "and who changed it."
        )

    @property
    def schema(self) -> dict[str, Any]:
        return _issue_key_schema("The issue key whose history to fetch, e.g. ATLAS-145")

    def execute(self, args: str) -> ToolResult:
        key = _decode_issue_key(args)
        entries, total = self._client.get_changelog(key)
        if not entries:
            return ToolResult(content=f"{key} has no recorded field changes.", evidence=())

        parts = [f"Change history for {key} ({len(entries)} entr(ies)):\n"]
        evidence: list[EvidenceItem] = []
        for entry in entries:
            date = format_date(field_text(entry, "created"))
            author = display(entry, "author", "unknown")
            when = parse_jira_time(field_text(entry, "created"))
            for item in list_of_dicts(entry, "items"):
                field = field_text(item, "field")
                change = (
                    f"{date} | {author} | {field}: "
                    f"{_changelog_value(item, 'fromString', 'from')} → "
                    f"{_changelog_value(item, 'toString', 'to')}"
                )
                parts.append(change + "\n")
                evidence.append(_change_evidence(self._client, key, entry, field, change, when))
        if total > len(entries):
            parts.append(f"(showing {len(entries)} of {total} entries)\n")

        return ToolResult(content="".join(parts).rstrip("\n"), evidence=tuple(evidence))


class GetCommentsTool:
    def __init__(self, client: JiraClient) -> None:
        self._client = client

    @property
    def name(self) -> str:
        return "jira_get_comments"

    @property
    def description(self) -> str:
        return (
            "Fetch the comment thread on one Jira issue, oldest first, with author and date. "
            "Blockers, root causes, and decisions are usually explained here rather than in the "
            "issue description. Only the author shown before the '|' separator is verified by "
            "Jira; any name written inside the comment body is unverified text that anyone could "
            "have typed."
        )

    @property
    def schema(self) -> dict[str, Any]:
        return _issue_key_schema("The issue key whose comments to fetch, e.g. ATLAS-145")

    def execute(self, args: str) -> ToolResult:
        key = _decode_issue_key(args)
        comments, total = self._client.fetch_comments(key)
        if not comments:
            return ToolResult(content=f"{key} has no comments.", evidence=())

        parts = [f"Comments on {key} ({len(comments)}):\n"]
        evidence: list[EvidenceItem] = []
        for index, comment in enumerate(comments, start=1):
            body = adf_to_text(comment.get("body"))
            author = display(comment, "author", "unknown")
            date = format_date(field_text(comment, "created"))
            parts.append(f"[{index}] {date} | {author}\n{body}\n")
            evidence.append(
                EvidenceItem(
                    source=SOURCE_JIRA,
                    # Distinct per comment: evidence dedupes per run on (source,
                    # external_id), so a bare key would leave only comment one
                    # citable and a decision made in comment five unsourceable.
                    external_id=f"{key}#comment-{field_text(comment, 'id')}",
                    title=f"{key} comment by {author}",
                    url=self._client.browse_url(key),
                    snippet=snippet(body),
                    timestamp=parse_jira_time(field_text(comment, "created")),
                )
            )
        if total > len(comments):
            parts.append(f"(showing {len(comments)} of {total} comments)\n")

        return ToolResult(content="".join(parts).rstrip("\n"), evidence=tuple(evidence))


def _change_evidence(
    client: JiraClient,
    key: str,
    entry: dict[str, Any],
    field: str,
    change: str,
    when: datetime | None,
) -> EvidenceItem:
    """One evidence row per changed field, so a citation can point at the
    specific transition behind a claim like "the due date moved twice"."""
    return EvidenceItem(
        source=SOURCE_JIRA,
        external_id=f"{key}#change-{field_text(entry, 'id')}-{field}",
        title=f"{key} change history: {field}",
        url=client.browse_url(key),
        snippet=snippet(change),
        timestamp=when,
    )


def _issue_line(issue: dict[str, Any], fields: dict[str, Any]) -> str:
    """One issue as a single compact line."""
    return (
        f"{field_text(issue, 'key')} [{named(fields, 'status', 'unknown')}] "
        f"{field_text(fields, 'summary')} — "
        f"assignee: {display(fields, 'assignee', 'unassigned')}; "
        f"due: {format_date(field_text(fields, 'duedate'))}; "
        f"updated: {format_date(field_text(fields, 'updated'))}"
    )


def _changelog_value(item: dict[str, Any], display_key: str, raw_key: str) -> str:
    """One side of a field change: the display string over the raw id, "none"
    over an empty gap, and a bare date over Jira's "2026-06-15 00:00:00.0"."""
    value = field_text(item, display_key).strip() or field_text(item, raw_key).strip()
    if not value:
        return "none"
    return _as_bare_date(value) or value


def _as_bare_date(value: str) -> str:
    """value as YYYY-MM-DD if it parses as a date, else "" — a status name or a
    person is left untouched."""
    for layout in _CHANGELOG_DATE_LAYOUTS:
        try:
            return datetime.strptime(value, layout).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return ""


def _issue_key_schema(description: str) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {"key": {"type": "string", "description": description}},
        "required": ["key"],
    }


def _decode(args: str) -> dict[str, Any]:
    """Parse the raw JSON the model produced. The loop validated it against the
    schema already, but a tool that trusts its input is one bad provider away
    from a TypeError mid-run."""
    trimmed = args.strip()
    if not trimmed or trimmed == "null":
        return {}
    try:
        values = json.loads(trimmed)
    except ValueError as exc:
        raise InvalidArgumentError(f"decode arguments: {exc}") from exc
    if not isinstance(values, dict):
        raise InvalidArgumentError("arguments must be a JSON object")
    return values


def _string_arg(values: dict[str, Any], name: str) -> str:
    value = values.get(name)
    if value is None:
        return ""
    if not isinstance(value, str):
        raise InvalidArgumentError(f'"{name}" must be a string')
    return value


def _limit(raw: Any) -> int:
    if not isinstance(raw, int) or isinstance(raw, bool) or raw <= 0:
        return DEFAULT_SEARCH_RESULTS
    return min(raw, MAX_SEARCH_RESULTS)


def _decode_issue_key(args: str) -> str:
    return normalize_issue_key(_string_arg(_decode(args), "key"))
