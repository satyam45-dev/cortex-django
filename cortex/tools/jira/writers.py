"""The Jira executors: the four writers that perform approved Jira actions.

A separate module from the tools, so the loop's registry has no import path to
anything that mutates.
"""

from __future__ import annotations

import json
from typing import Any

from cortex.tools import InvalidArgumentError
from cortex.tools.jira.client import JiraClient
from cortex.tools.jira.write import add_comment, create_issue, transition_to_status, update_issue
from cortex.tools.jira.writetools import (
    ACTION_ADD_COMMENT,
    ACTION_CREATE_ISSUE,
    ACTION_TRANSITION_ISSUE,
    ACTION_UPDATE_ISSUE,
    changed_field_names,
    to_issue_update,
)
from cortex.tools.write import WriteOutcome, Writer, quoted


def new_writers(client: JiraClient) -> list[Writer]:
    """The Jira executors, built per user from their own connection."""
    return [
        CreateIssueWriter(client),
        UpdateIssueWriter(client),
        AddCommentWriter(client),
        TransitionIssueWriter(client),
    ]


class _JiraWriter:
    def __init__(self, client: JiraClient) -> None:
        self._client = client


class CreateIssueWriter(_JiraWriter):
    def action(self) -> str:
        return ACTION_CREATE_ISSUE

    def execute(self, payload: str) -> WriteOutcome:
        decoded = _decode(payload)
        summary = str(decoded.get("summary") or "")
        labels = decoded.get("labels")
        key = create_issue(
            self._client,
            project_key=str(decoded.get("project_key") or ""),
            summary=summary,
            description=str(decoded.get("description") or ""),
            issue_type=str(decoded.get("issue_type") or ""),
            labels=[item for item in labels if isinstance(item, str)]
            if isinstance(labels, list)
            else (),
            due_date=str(decoded.get("due_date") or ""),
        )
        return WriteOutcome(
            summary=f"the issue was created as {key} ({quoted(summary)})",
            detail={"issue_key": key, "summary": summary, "url": self._client.browse_url(key)},
        )


class UpdateIssueWriter(_JiraWriter):
    def action(self) -> str:
        return ACTION_UPDATE_ISSUE

    def execute(self, payload: str) -> WriteOutcome:
        decoded = _decode(payload)
        key = str(decoded.get("key") or "")
        fields = decoded.get("fields")
        if not isinstance(fields, dict):
            raise InvalidArgumentError("jira: the approved payload has no fields object")
        update_issue(self._client, key, to_issue_update(fields))
        changed = changed_field_names(fields)
        return WriteOutcome(
            summary=f"{key} was updated ({', '.join(changed)})",
            detail={"issue_key": key, "changed": changed, "url": self._client.browse_url(key)},
        )


class AddCommentWriter(_JiraWriter):
    def action(self) -> str:
        return ACTION_ADD_COMMENT

    def execute(self, payload: str) -> WriteOutcome:
        decoded = _decode(payload)
        key = str(decoded.get("key") or "")
        add_comment(self._client, key, str(decoded.get("body") or ""))
        return WriteOutcome(
            summary=f"the comment was posted on {key}",
            detail={"issue_key": key, "url": self._client.browse_url(key)},
        )


class TransitionIssueWriter(_JiraWriter):
    def action(self) -> str:
        return ACTION_TRANSITION_ISSUE

    def execute(self, payload: str) -> WriteOutcome:
        decoded = _decode(payload)
        key = str(decoded.get("key") or "")
        status = str(decoded.get("to_status") or "")
        # By status NAME, not the proposal's stored transition_id: ids are
        # workflow-local and the proposal may be hours old, so a stale id would
        # be a silently wrong move rather than a clear "cannot move there".
        transition_to_status(self._client, key, status)
        return WriteOutcome(
            summary=f"{key} was moved to {status}",
            detail={"issue_key": key, "status": status, "url": self._client.browse_url(key)},
        )


def _decode(payload: str) -> dict[str, Any]:
    try:
        decoded = json.loads(payload or "{}")
    except ValueError as exc:
        raise InvalidArgumentError(f"jira: decode approved payload: {exc}") from exc
    if not isinstance(decoded, dict):
        raise InvalidArgumentError("jira: the approved payload is not a JSON object")
    return decoded
