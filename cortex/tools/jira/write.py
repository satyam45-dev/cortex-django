"""Write operations against Jira, and the reads a proposal validates with.

Ports `internal/tools/jira/write.go`. `JiraClient` is read-only by design, so
these drive its transport directly: nothing a model can invoke reaches this
module — the write tools propose, a person approves, and the execution task
calls in here.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote

from cortex.tools import InvalidArgumentError
from cortex.tools.jira.adf import text_to_adf
from cortex.tools.jira.client import (
    ISSUE_FIELD_SET,
    JiraAPIError,
    JiraClient,
    field_text,
    list_of_dicts,
    normalize_issue_key,
    sub_object,
)

logger = logging.getLogger(__name__)

PROJECT_KEY_PATTERN = re.compile(r"^[A-Z][A-Z0-9]{1,9}$")

# Every software template provides Task, so a blank issue type defaults to it.
DEFAULT_ISSUE_TYPE = "Task"


@dataclass(frozen=True)
class Transition:
    """One workflow move available on an issue right now."""

    id: str
    name: str
    to_name: str


@dataclass
class IssueUpdate:
    """A set of field changes. Every field is optional so that "not mentioned"
    and "set to empty" stay different things — clearing a due date is a real
    request, and a plain string could not express it."""

    summary: str | None = None
    description: str | None = None
    due_date: str | None = None
    labels: list[str] | None = None

    def empty(self) -> bool:
        return (
            self.summary is None
            and self.description is None
            and self.due_date is None
            and self.labels is None
        )


def get_project(client: JiraClient, key: str) -> dict[str, Any] | None:
    """One project by key, or None when it does not exist."""
    if not PROJECT_KEY_PATTERN.match(key):
        raise InvalidArgumentError(f"jira: {key!r} is not a valid project key")
    try:
        payload = client.get(f"/rest/api/3/project/{quote(key, safe='')}")
    except JiraAPIError as exc:
        if exc.not_found():
            return None
        raise
    return payload if isinstance(payload, dict) else None


def issue_type_names(project: dict[str, Any]) -> list[str]:
    """The issue type names a project accepts, sorted.

    Read at proposal time so an unknown type comes back to the model as a
    correctable observation naming the valid ones, rather than as a 400 after a
    human already approved the issue.
    """
    names = [field_text(item, "name") for item in list_of_dicts(project, "issueTypes")]
    return sorted(name for name in names if name)


def fetch_issue(client: JiraClient, key: str) -> dict[str, Any]:
    """One issue with the full field set.

    The single-issue fetch rather than a search: the search field set omits
    description and labels, and a before/after silently showing an empty
    "before" for those would be worse than showing none.
    """
    try:
        payload = client.get(
            f"/rest/api/3/issue/{quote(key, safe='')}", {"fields": ISSUE_FIELD_SET}
        )
    except JiraAPIError as exc:
        if exc.not_found():
            # An argument error, so a model that invented a key is told to fix
            # it rather than the run treating it as an outage worth retrying.
            raise InvalidArgumentError(f"jira: no issue {key}") from exc
        raise
    return payload if isinstance(payload, dict) else {}


def transitions(client: JiraClient, issue_key: str) -> list[Transition]:
    """The transitions currently available on an issue.

    Transition ids are per-project in a team-managed site and depend on the
    issue's current status, so they are re-read before every move.
    """
    key = normalize_issue_key(issue_key)
    payload = client.get(f"/rest/api/3/issue/{quote(key, safe='')}/transitions")
    return [
        Transition(
            id=field_text(item, "id"),
            name=field_text(item, "name"),
            to_name=field_text(sub_object(item, "to"), "name"),
        )
        for item in list_of_dicts(payload, "transitions")
    ]


def create_issue(
    client: JiraClient,
    *,
    project_key: str,
    summary: str,
    description: str = "",
    issue_type: str = "",
    priority: str = "",
    labels: Sequence[str] = (),
    due_date: str = "",
) -> str:
    """Create one issue and return its key.

    Optional fields are shed and the request retried on a 400, because which
    fields a project exposes depends on its template and screen configuration.
    Priority goes first — it is decorative — and the labels and due date go last
    and loudly, because they carry the intended owner and the original deadline.
    """

    def build(stage: int) -> dict[str, Any]:
        fields: dict[str, Any] = {
            "project": {"key": project_key},
            "summary": summary,
            "issuetype": {"name": issue_type.strip() or DEFAULT_ISSUE_TYPE},
        }
        if description:
            fields["description"] = text_to_adf(description)
        if stage < 1 and priority:
            fields["priority"] = {"name": priority}
        if stage < 2:
            if labels:
                fields["labels"] = sanitize_labels(labels)
            if due_date:
                fields["duedate"] = due_date
        return {"fields": fields}

    first_error: Exception | None = None
    for stage in range(3):
        try:
            created = client.transport.post("/rest/api/3/issue", build(stage))
        except JiraAPIError as exc:
            if exc.status_code != 400:
                raise
            first_error = first_error or exc
            logger.warning(
                "jira: issue rejected, retrying with fewer fields",
                extra={"project": project_key, "stage": stage},
            )
            continue
        key = field_text(created, "key")
        if key:
            return key
    raise first_error or JiraAPIError(400, [f"could not create an issue in {project_key}"])


def update_issue(client: JiraClient, issue_key: str, update: IssueUpdate) -> None:
    """Apply field changes to one issue.

    Unlike `create_issue` this sheds nothing: a human approved a specific set of
    changes, and quietly applying some of them is worse than applying none and
    saying which field the project rejected.
    """
    key = normalize_issue_key(issue_key)
    if update.empty():
        raise InvalidArgumentError(f"jira: update of {key} changes no fields")

    fields: dict[str, Any] = {}
    if update.summary is not None:
        fields["summary"] = update.summary
    if update.description is not None:
        fields["description"] = text_to_adf(update.description)
    if update.due_date is not None:
        # An empty string clears the date; Jira wants null rather than "".
        fields["duedate"] = update.due_date or None
    if update.labels is not None:
        fields["labels"] = sanitize_labels(update.labels)

    client.transport.put(
        f"/rest/api/3/issue/{quote(key, safe='')}", {"fields": fields}, decode=False
    )


def add_comment(client: JiraClient, issue_key: str, text: str) -> None:
    """Post a comment. The text is converted to ADF, which REST v3 requires."""
    key = normalize_issue_key(issue_key)
    client.transport.post(
        f"/rest/api/3/issue/{quote(key, safe='')}/comment",
        {"body": text_to_adf(text)},
        decode=False,
    )


def transition_to_status(client: JiraClient, issue_key: str, status_name: str) -> None:
    """Move an issue to the named status.

    Matched on the destination status rather than the transition's label —
    boards name the transition after the action ("Start progress") while people
    name the state ("In Progress") — falling back to the transition name.
    """
    key = normalize_issue_key(issue_key)
    available = transitions(client, key)
    target = status_name.strip().lower()

    chosen = next((t for t in available if t.to_name.strip().lower() == target), None)
    if chosen is None:
        chosen = next((t for t in available if t.name.strip().lower() == target), None)
    if chosen is None:
        names = ", ".join(f"{t.name}→{t.to_name}" for t in available)
        raise InvalidArgumentError(
            f"jira: no transition on {key} leads to status {status_name!r} (available: {names})"
        )

    client.transport.post(
        f"/rest/api/3/issue/{quote(key, safe='')}/transitions",
        {"transition": {"id": chosen.id}},
        decode=False,
    )


def sanitize_labels(labels: Sequence[str]) -> list[str]:
    """Make labels acceptable to Jira, which rejects whitespace. Spaces become
    hyphens rather than vanishing, so "Priya Raman" stays legible."""
    out: list[str] = []
    seen: set[str] = set()
    for label in labels:
        cleaned = "-".join(label.split()).lower().strip("-")
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        out.append(cleaned)
    return out
