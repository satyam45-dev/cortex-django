"""The seven writers: the only code that mutates an upstream system."""

from __future__ import annotations

import base64
import json
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest

from cortex.tools import InvalidArgumentError
from cortex.tools.gmail import GmailClient
from cortex.tools.gmail.send import OutgoingMessage, build_outgoing
from cortex.tools.gmail.writers import new_writers as gmail_writers
from cortex.tools.gmail.writetools import WriteConfig
from cortex.tools.jira import JiraAPIError, JiraClient
from cortex.tools.jira.writers import new_writers as jira_writers
from cortex.tools.notion import NotionAPIError, NotionClient
from cortex.tools.notion.writers import new_writers as notion_writers
from cortex.tools.write import Writer
from tests.test_write_tools import (
    GMAIL_BASE,
    JIRA_BASE,
    NOTION_BASE,
    PAGE_ID,
    TRANSITIONS,
    StaticTokens,
)


class Upstream:
    """Serves scripted responses by (method, path) and records every request."""

    def __init__(self, routes: dict[tuple[str, str], Any]) -> None:
        self._routes = routes
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        handler = self._routes.get((request.method, request.url.path))
        if handler is None:
            return httpx.Response(404, json={"errorMessages": ["no route"]})
        if callable(handler):
            return handler(request)
        return httpx.Response(200, json=handler)

    def bodies(self, method: str, path: str) -> list[Any]:
        return [
            json.loads(request.content)
            for request in self.requests
            if request.method == method and request.url.path == path
        ]

    def count(self, method: str, path: str) -> int:
        return len([r for r in self.requests if r.method == method and r.url.path == path])


def writers_for(
    upstream: Upstream, kind: str, config: WriteConfig | None = None
) -> dict[str, Writer]:
    transport = httpx.MockTransport(upstream)
    if kind == "jira":
        built = jira_writers(
            JiraClient(
                base_url=JIRA_BASE,
                email="a@b.test",
                api_token="token",
                http_client=httpx.Client(transport=transport),
                min_interval=-1.0,
                max_retries=1,
            )
        )
    elif kind == "notion":
        built = notion_writers(
            NotionClient(
                token="secret",
                base_url=NOTION_BASE,
                http_client=httpx.Client(transport=transport),
                min_interval=-1.0,
                max_retries=1,
            )
        )
    else:
        built = gmail_writers(
            GmailClient(
                token_source=StaticTokens(),
                allow_unscoped=True,
                base_url=GMAIL_BASE,
                http_client=httpx.Client(transport=transport),
                min_interval=-1.0,
                max_retries=1,
            ),
            config or WriteConfig(sender="me@x.test"),
        )
    return {writer.action(): writer for writer in built}


# ------------------------------------------------------------------ gmail --

SEND_PATH = "/gmail/v1/users/me/messages/send"


def test_gmail_send_posts_the_raw_message_and_reports_the_ids() -> None:
    upstream = Upstream({("POST", SEND_PATH): {"id": "19a", "threadId": "thread-1"}})
    writers = writers_for(upstream, "gmail")
    outcome = writers["gmail.send"].execute(
        json.dumps(
            {
                "from": "me@x.test",
                "to": ["a@y.test"],
                "subject": "Hello",
                "body": "Hi there",
                "thread_id": "thread-1",
                "in_reply_to": "<abc@provider>",
                "references": "<abc@provider>",
            }
        )
    )

    body = upstream.bodies("POST", SEND_PATH)[0]
    raw = base64.urlsafe_b64decode(body["raw"]).decode()
    assert body["threadId"] == "thread-1"
    # Both the threadId and the RFC headers: one threads it in the sender's own
    # mailbox, the other in every other client.
    assert "In-Reply-To: <abc@provider>" in raw
    assert "References: <abc@provider>" in raw
    assert 'Content-Type: text/plain; charset="UTF-8"' in raw
    assert outcome.detail["message_id"] == "19a"
    assert outcome.summary == 'the email was sent to a@y.test with the subject "Hello"'


def test_gmail_send_revalidates_an_edited_payload_before_sending() -> None:
    """A human may have edited the payload after approving; an edited one has
    never been through the proposal-time checks at all."""
    upstream = Upstream({("POST", SEND_PATH): {"id": "19a", "threadId": "t"}})
    writers = writers_for(upstream, "gmail")
    with pytest.raises(InvalidArgumentError, match="in_reply_to contains a line break"):
        writers["gmail.send"].execute(
            json.dumps(
                {
                    "from": "me@x.test",
                    "to": ["a@y.test"],
                    "subject": "Hello",
                    "body": "Hi",
                    "in_reply_to": "<x>\r\nBcc: victim@elsewhere.test",
                }
            )
        )
    assert upstream.requests == []


def test_gmail_send_enforces_the_allowlist_on_an_edited_recipient() -> None:
    upstream = Upstream({("POST", SEND_PATH): {"id": "19a", "threadId": "t"}})
    writers = writers_for(
        upstream, "gmail", WriteConfig(sender="me@x.test", allowed_domains=("partner.test",))
    )
    with pytest.raises(InvalidArgumentError, match="outside that"):
        writers["gmail.send"].execute(
            json.dumps({"to": ["a@elsewhere.test"], "subject": "S", "body": "B"})
        )
    assert upstream.requests == []


def test_a_non_ascii_body_is_base64_encoded() -> None:
    raw = build_outgoing(
        OutgoingMessage(from_address="me@x.test", to=("a@y.test",), subject="Olá", body="Não"),
        datetime(2026, 9, 14, 12, 0, tzinfo=UTC),
    )
    assert "Content-Transfer-Encoding: base64" in raw
    assert "Subject: =?utf-8?" in raw


def test_an_ascii_body_is_sent_7bit() -> None:
    raw = build_outgoing(
        OutgoingMessage(from_address="me@x.test", to=("a@y.test",), subject="Hi", body="There"),
        datetime(2026, 9, 14, 12, 0, tzinfo=UTC),
    )
    assert "Content-Transfer-Encoding: 7bit" in raw
    assert raw.endswith("\r\n\r\nThere")


# ------------------------------------------------------------------- jira --

ISSUE_PATH = "/rest/api/3/issue"


def test_jira_create_issue_posts_and_reports_the_key() -> None:
    upstream = Upstream({("POST", ISSUE_PATH): {"id": "1", "key": "ATLAS-101"}})
    writers = writers_for(upstream, "jira")
    outcome = writers["jira.create_issue"].execute(
        json.dumps(
            {
                "project_key": "ATLAS",
                "issue_type": "Task",
                "summary": "Ship it",
                "labels": ["payments"],
                "due_date": "2026-10-01",
            }
        )
    )
    fields = upstream.bodies("POST", ISSUE_PATH)[0]["fields"]
    assert fields["project"] == {"key": "ATLAS"}
    assert fields["duedate"] == "2026-10-01"
    assert outcome.detail["issue_key"] == "ATLAS-101"
    assert outcome.summary == 'the issue was created as ATLAS-101 ("Ship it")'


def test_jira_create_issue_sheds_optional_fields_on_a_400() -> None:
    """Which fields a project exposes depends on its template, so a rejection
    retries without them rather than failing the approved write outright."""
    attempts: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        attempts.append(body["fields"])
        if "labels" in body["fields"] or "duedate" in body["fields"]:
            return httpx.Response(400, json={"errorMessages": ["field not on screen"]})
        return httpx.Response(200, json={"key": "ATLAS-102"})

    upstream = Upstream({("POST", ISSUE_PATH): handler})
    writers = writers_for(upstream, "jira")
    outcome = writers["jira.create_issue"].execute(
        json.dumps(
            {
                "project_key": "ATLAS",
                "summary": "x",
                "labels": ["a"],
                "due_date": "2026-10-01",
            }
        )
    )
    assert outcome.detail["issue_key"] == "ATLAS-102"
    assert "labels" not in attempts[-1]


def test_jira_update_issue_sheds_nothing() -> None:
    """Approved changes are all-or-nothing: applying some of them quietly is
    worse than applying none and saying which field the project rejected."""
    upstream = Upstream(
        {
            ("PUT", "/rest/api/3/issue/ATLAS-4"): lambda r: httpx.Response(
                400, json={"errorMessages": ["duedate is not on the screen"]}
            )
        }
    )
    writers = writers_for(upstream, "jira")
    with pytest.raises(JiraAPIError):
        writers["jira.update_issue"].execute(
            json.dumps({"key": "ATLAS-4", "fields": {"summary": "New", "due_date": "2026-10-01"}})
        )


def test_jira_update_issue_clears_a_due_date_with_null() -> None:
    upstream = Upstream({("PUT", "/rest/api/3/issue/ATLAS-4"): {}})
    writers = writers_for(upstream, "jira")
    outcome = writers["jira.update_issue"].execute(
        json.dumps({"key": "ATLAS-4", "fields": {"due_date": ""}})
    )
    body = upstream.bodies("PUT", "/rest/api/3/issue/ATLAS-4")[0]
    assert body["fields"]["duedate"] is None
    assert outcome.summary == "ATLAS-4 was updated (due date)"


def test_jira_add_comment_converts_to_adf() -> None:
    upstream = Upstream({("POST", "/rest/api/3/issue/ATLAS-4/comment"): {}})
    writers = writers_for(upstream, "jira")
    outcome = writers["jira.add_comment"].execute(
        json.dumps({"key": "ATLAS-4", "body": "Shipping Friday."})
    )
    body = upstream.bodies("POST", "/rest/api/3/issue/ATLAS-4/comment")[0]
    assert body["body"]["type"] == "doc"
    assert outcome.summary == "the comment was posted on ATLAS-4"


def test_jira_transition_rematches_by_status_name_not_the_stored_id() -> None:
    """Transition ids are workflow-local and the proposal may be hours old."""
    upstream = Upstream(
        {
            ("GET", "/rest/api/3/issue/ATLAS-4/transitions"): TRANSITIONS,
            ("POST", "/rest/api/3/issue/ATLAS-4/transitions"): {},
        }
    )
    writers = writers_for(upstream, "jira")
    outcome = writers["jira.transition_issue"].execute(
        json.dumps({"key": "ATLAS-4", "to_status": "Done", "transition_id": "999"})
    )
    body = upstream.bodies("POST", "/rest/api/3/issue/ATLAS-4/transitions")[0]
    assert body["transition"]["id"] == "31"
    assert outcome.summary == "ATLAS-4 was moved to Done"


# ----------------------------------------------------------------- notion --

CHILDREN_PATH = f"/v1/blocks/{PAGE_ID}/children"


def test_notion_append_chunks_and_reports_the_block_count() -> None:
    upstream = Upstream({("PATCH", CHILDREN_PATH): {}})
    writers = writers_for(upstream, "notion")
    markdown = "\n".join(f"- item {index}" for index in range(150))
    outcome = writers["notion.append_to_page"].execute(
        json.dumps({"page_id": PAGE_ID, "markdown": markdown, "page_title": "Launch plan"})
    )
    bodies = upstream.bodies("PATCH", CHILDREN_PATH)
    # Notion caps children at 100 per request.
    assert [len(body["children"]) for body in bodies] == [100, 50]
    assert outcome.detail["blocks"] == 150
    assert outcome.summary == '150 blocks was added to the Notion page "Launch plan"'


def test_notion_wraps_a_capability_refusal_with_the_fix() -> None:
    """Notion exposes no endpoint reporting an integration's capabilities, so
    this message is the only way a person learns what to tick."""
    upstream = Upstream(
        {
            ("PATCH", CHILDREN_PATH): lambda r: httpx.Response(
                403, json={"code": "restricted_resource", "message": "denied"}
            )
        }
    )
    writers = writers_for(upstream, "notion")
    with pytest.raises(NotionAPIError, match="Insert content"):
        writers["notion.append_to_page"].execute(
            json.dumps({"page_id": PAGE_ID, "markdown": "- one"})
        )


def test_notion_create_page_posts_then_appends_the_remainder() -> None:
    created_id = "11111111-2222-3333-4444-555555555555"
    upstream = Upstream(
        {
            ("POST", "/v1/pages"): {"id": created_id, "url": "https://notion.so/new"},
            ("PATCH", f"/v1/blocks/{created_id}/children"): {},
        }
    )
    writers = writers_for(upstream, "notion")
    markdown = "\n".join(f"- item {index}" for index in range(120))
    outcome = writers["notion.create_page"].execute(
        json.dumps({"parent_page_id": PAGE_ID, "title": "Postmortem", "markdown": markdown})
    )
    created = upstream.bodies("POST", "/v1/pages")[0]
    assert len(created["children"]) == 100
    assert len(upstream.bodies("PATCH", f"/v1/blocks/{created_id}/children")[0]["children"]) == 20
    assert outcome.detail["url"] == "https://notion.so/new"
    assert outcome.summary == 'the Notion page "Postmortem" was created'


DRAFTS_PATH = "/gmail/v1/users/me/drafts"


def test_gmail_draft_saves_to_drafts_and_sends_nothing() -> None:
    upstream = Upstream(
        {("POST", DRAFTS_PATH): {"id": "r-1", "message": {"id": "m-1", "threadId": "t"}}}
    )
    writers = writers_for(upstream, "gmail", WriteConfig(sender="me@x.test", can_draft=True))
    outcome = writers["gmail.draft"].execute(
        json.dumps({"to": ["a@y.test"], "subject": "Hello", "body": "Hi", "thread_id": "t"})
    )

    body = upstream.bodies("POST", DRAFTS_PATH)[0]
    assert body["message"]["threadId"] == "t"
    assert "From: me@x.test" in base64.urlsafe_b64decode(body["message"]["raw"]).decode()
    assert not upstream.bodies("POST", SEND_PATH)
    assert outcome.detail["draft_id"] == "r-1" and outcome.detail["message_id"] == "m-1"
    assert outcome.summary == 'a draft to a@y.test with the subject "Hello" was saved to Drafts'


def test_without_the_compose_scope_there_is_no_draft_writer() -> None:
    assert "gmail.draft" not in writers_for(Upstream({}), "gmail")
