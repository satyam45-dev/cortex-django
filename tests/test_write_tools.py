"""The seven write tools: every one validates, proposes, and mutates nothing."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from cortex.tools import InvalidArgumentError, Proposal, ToolResult
from cortex.tools.gmail import GmailClient
from cortex.tools.gmail.writetools import MAX_RECIPIENTS, WriteConfig
from cortex.tools.gmail.writetools import new_write_tools as gmail_write_tools
from cortex.tools.jira import JiraClient
from cortex.tools.jira.writetools import new_write_tools as jira_write_tools
from cortex.tools.notion import NotionClient
from cortex.tools.notion.writetools import new_write_tools as notion_write_tools

JIRA_BASE = "https://acme.atlassian.net"
GMAIL_BASE = "https://gmail.test"
NOTION_BASE = "https://notion.test"

PAGE_ID = "3c34fab1-2b9b-80d6-8cfb-c64d5b8cebe0"


class ReadOnlyUpstream:
    """Serves recorded JSON for GETs and **raises** on anything else."""

    def __init__(self, routes: dict[str, Any]) -> None:
        self._routes = routes
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.method != "GET":
            raise AssertionError(
                f"a write tool issued {request.method} {request.url.path} while only proposing"
            )
        payload = self._routes.get(request.url.path)
        if payload is None:
            return httpx.Response(404, json={"errorMessages": [f"no route for {request.url.path}"]})
        return httpx.Response(200, json=payload)

    @property
    def methods(self) -> set[str]:
        return {request.method for request in self.requests}


class StaticTokens:
    def access_token(self) -> str:
        return "access-token"


def jira_client(upstream: ReadOnlyUpstream) -> JiraClient:
    return JiraClient(
        base_url=JIRA_BASE,
        email="a@b.test",
        api_token="token",
        http_client=httpx.Client(transport=httpx.MockTransport(upstream)),
        min_interval=-1.0,
    )


def gmail_client(upstream: ReadOnlyUpstream) -> GmailClient:
    return GmailClient(
        token_source=StaticTokens(),
        allow_unscoped=True,
        base_url=GMAIL_BASE,
        http_client=httpx.Client(transport=httpx.MockTransport(upstream)),
        min_interval=-1.0,
    )


def notion_client(upstream: ReadOnlyUpstream) -> NotionClient:
    return NotionClient(
        token="secret",
        base_url=NOTION_BASE,
        http_client=httpx.Client(transport=httpx.MockTransport(upstream)),
        min_interval=-1.0,
    )


def proposal_of(result: ToolResult) -> Proposal:
    assert result.proposal is not None
    return result.proposal


# ------------------------------------------------------------------- jira --

ISSUE = {
    "key": "ATLAS-4",
    "fields": {
        "summary": "Integrate refunds API",
        "description": None,
        "duedate": "2026-07-10",
        "labels": ["payments"],
        "status": {"name": "In Progress"},
    },
}

PROJECT = {
    "id": "1",
    "key": "ATLAS",
    "name": "Project Atlas",
    "issueTypes": [{"id": "1", "name": "Task"}, {"id": "2", "name": "Bug"}],
}

TRANSITIONS = {
    "transitions": [
        {"id": "11", "name": "Start progress", "to": {"name": "In Progress"}},
        {"id": "31", "name": "Done", "to": {"name": "Done"}},
    ]
}


def jira_tools_for(routes: dict[str, Any]) -> tuple[dict[str, Any], ReadOnlyUpstream]:
    upstream = ReadOnlyUpstream(routes)
    tools = {tool.name: tool for tool in jira_write_tools(jira_client(upstream))}
    return tools, upstream


def test_create_issue_proposes_and_writes_nothing() -> None:
    tools, upstream = jira_tools_for({"/rest/api/3/project/ATLAS": PROJECT})
    result = tools["jira_create_issue"].execute(
        json.dumps({"project_key": "atlas", "summary": "Ship it", "labels": ["Priya Raman"]})
    )
    proposal = proposal_of(result)

    assert upstream.methods == {"GET"}
    assert proposal.source == "jira"
    assert proposal.action == "jira.create_issue"
    assert proposal.payload["project_key"] == "ATLAS"
    assert proposal.payload["issue_type"] == "Task"
    assert proposal.payload["project_name"] == "Project Atlas"
    # Jira labels cannot contain spaces, so they are hyphenated rather than lost.
    assert proposal.payload["labels"] == ["priya-raman"]
    assert proposal.summary == 'create a Task in ATLAS: "Ship it"'
    assert "PROPOSED, NOT YET DONE" in result.content
    assert result.evidence == ()


def test_create_issue_resolves_the_issue_type_case_insensitively() -> None:
    tools, _ = jira_tools_for({"/rest/api/3/project/ATLAS": PROJECT})
    result = tools["jira_create_issue"].execute(
        json.dumps({"project_key": "ATLAS", "summary": "x", "issue_type": "bug"})
    )
    assert proposal_of(result).payload["issue_type"] == "Bug"


def test_create_issue_names_the_available_types_on_a_miss() -> None:
    tools, _ = jira_tools_for({"/rest/api/3/project/ATLAS": PROJECT})
    with pytest.raises(InvalidArgumentError, match="Available: Bug, Task"):
        tools["jira_create_issue"].execute(
            json.dumps({"project_key": "ATLAS", "summary": "x", "issue_type": "Epic"})
        )


def test_create_issue_rejects_a_malformed_due_date() -> None:
    tools, _ = jira_tools_for({"/rest/api/3/project/ATLAS": PROJECT})
    with pytest.raises(InvalidArgumentError, match="YYYY-MM-DD"):
        tools["jira_create_issue"].execute(
            json.dumps({"project_key": "ATLAS", "summary": "x", "due_date": "October 1st"})
        )


def test_update_issue_keeps_absent_and_blank_apart() -> None:
    tools, upstream = jira_tools_for({"/rest/api/3/issue/ATLAS-4": ISSUE})
    result = tools["jira_update_issue"].execute(
        json.dumps({"key": "ATLAS-4", "fields": {"summary": "New", "due_date": ""}})
    )
    payload = proposal_of(result).payload

    assert upstream.methods == {"GET"}
    # An unmentioned field is "unchanged"; an empty due date is "clear it".
    assert "description" not in payload["fields"]
    assert payload["fields"]["due_date"] == ""
    assert payload["before"] == {"summary": "Integrate refunds API", "due_date": "2026-07-10"}
    assert result.proposal is not None
    assert result.proposal.summary == "change summary, due date on ATLAS-4"


def test_update_issue_with_no_changed_fields_raises() -> None:
    tools, _ = jira_tools_for({"/rest/api/3/issue/ATLAS-4": ISSUE})
    with pytest.raises(InvalidArgumentError, match="changes no fields"):
        tools["jira_update_issue"].execute(json.dumps({"key": "ATLAS-4", "fields": {}}))


def test_add_comment_carries_the_issue_summary_for_the_card() -> None:
    tools, upstream = jira_tools_for({"/rest/api/3/issue/ATLAS-4": ISSUE})
    result = tools["jira_add_comment"].execute(
        json.dumps({"key": "atlas-4", "body": "Shipping Friday."})
    )
    proposal = proposal_of(result)

    assert upstream.methods == {"GET"}
    assert proposal.payload["issue_summary"] == "Integrate refunds API"
    assert proposal.summary == 'comment on ATLAS-4 ("Integrate refunds API")'


def test_add_comment_rejects_an_empty_body() -> None:
    tools, _ = jira_tools_for({"/rest/api/3/issue/ATLAS-4": ISSUE})
    with pytest.raises(InvalidArgumentError, match="comment is empty"):
        tools["jira_add_comment"].execute(json.dumps({"key": "ATLAS-4", "body": "   "}))


def test_transition_resolves_the_id_and_names_where_it_came_from() -> None:
    tools, upstream = jira_tools_for(
        {
            "/rest/api/3/issue/ATLAS-4/transitions": TRANSITIONS,
            "/rest/api/3/issue/ATLAS-4": ISSUE,
        }
    )
    result = tools["jira_transition_issue"].execute(
        json.dumps({"key": "ATLAS-4", "to_status": "done"})
    )
    proposal = proposal_of(result)

    assert upstream.methods == {"GET"}
    assert proposal.payload == {
        "key": "ATLAS-4",
        "to_status": "Done",
        "transition_id": "31",
        "from_status": "In Progress",
    }
    assert proposal.summary == "move ATLAS-4 from In Progress to Done"


def test_transition_to_an_unreachable_status_names_the_options() -> None:
    tools, _ = jira_tools_for({"/rest/api/3/issue/ATLAS-4/transitions": TRANSITIONS})
    with pytest.raises(InvalidArgumentError) as caught:
        tools["jira_transition_issue"].execute(
            json.dumps({"key": "ATLAS-4", "to_status": "Shipped"})
        )
    assert str(caught.value) == (
        'jira: ATLAS-4 cannot move to "Shipped" from where it is now. Available: In Progress, Done'
    )


# ------------------------------------------------------------------ gmail --

REPLY_MESSAGE = {
    "id": "18f",
    "threadId": "thread-1",
    "payload": {
        "headers": [
            {"name": "Message-ID", "value": "<abc@provider>"},
            {"name": "References", "value": "<root@provider>"},
            {"name": "Subject", "value": "v3 refunds sandbox"},
            {"name": "From", "value": "provider@y.test"},
        ]
    },
}


def gmail_tool_for(routes: dict[str, Any], config: WriteConfig) -> tuple[Any, ReadOnlyUpstream]:
    upstream = ReadOnlyUpstream(routes)
    tool = gmail_write_tools(gmail_client(upstream), config)[0]
    return tool, upstream


def test_send_email_proposes_the_complete_message() -> None:
    tool, upstream = gmail_tool_for({}, WriteConfig(sender="me@x.test"))
    result = tool.execute(
        json.dumps({"to": ["a@y.test"], "subject": "Hello", "body_markdown": "Hi there"})
    )
    proposal = proposal_of(result)

    assert upstream.requests == []
    assert proposal.action == "gmail.send"
    assert proposal.payload == {
        "from": "me@x.test",
        "to": ["a@y.test"],
        "subject": "Hello",
        "body": "Hi there",
    }
    assert proposal.summary == 'send an email from me@x.test to a@y.test, subject "Hello"'


def test_reply_threading_is_resolved_at_proposal_time() -> None:
    tool, _ = gmail_tool_for(
        {"/gmail/v1/users/me/messages/18f": REPLY_MESSAGE}, WriteConfig(sender="me@x.test")
    )
    result = tool.execute(json.dumps({"body_markdown": "Agreed.", "reply_to_message_id": "18f"}))
    payload = proposal_of(result).payload

    assert payload["thread_id"] == "thread-1"
    assert payload["in_reply_to"] == "<abc@provider>"
    assert payload["references"] == "<root@provider> <abc@provider>"
    # The recipient and the subject default to the original's.
    assert payload["to"] == ["provider@y.test"]
    assert payload["subject"] == "Re: v3 refunds sandbox"


@pytest.mark.parametrize("original", ["Re: already", "RE: already", "re: already"])
def test_a_reply_subject_is_never_double_prefixed(original: str) -> None:
    message = json.loads(json.dumps(REPLY_MESSAGE))
    message["payload"]["headers"][2]["value"] = original
    tool, _ = gmail_tool_for(
        {"/gmail/v1/users/me/messages/18f": message}, WriteConfig(sender="me@x.test")
    )
    result = tool.execute(json.dumps({"body_markdown": "ok", "reply_to_message_id": "18f"}))
    assert proposal_of(result).payload["subject"] == original


def test_send_email_with_no_recipient_names_both_ways_to_set_one() -> None:
    tool, _ = gmail_tool_for({}, WriteConfig(sender="me@x.test"))
    with pytest.raises(InvalidArgumentError) as caught:
        tool.execute(json.dumps({"subject": "Hi", "body_markdown": "Hello"}))
    assert "`to`" in str(caught.value)
    assert "`reply_to_message_id`" in str(caught.value)


def test_send_email_refuses_more_than_the_recipient_limit() -> None:
    tool, _ = gmail_tool_for({}, WriteConfig(sender="me@x.test"))
    recipients = [f"user{index}@y.test" for index in range(MAX_RECIPIENTS + 1)]
    with pytest.raises(InvalidArgumentError, match="more than the limit of 25"):
        tool.execute(json.dumps({"to": recipients, "subject": "Hi", "body_markdown": "Hello"}))


def test_send_email_enforces_the_domain_allowlist() -> None:
    tool, _ = gmail_tool_for({}, WriteConfig(sender="me@x.test", allowed_domains=("partner.test",)))
    with pytest.raises(InvalidArgumentError, match="outside that"):
        tool.execute(json.dumps({"to": ["a@elsewhere.test"], "subject": "S", "body_markdown": "B"}))


def test_send_email_refuses_a_blank_subject_with_no_reply_context() -> None:
    tool, _ = gmail_tool_for({}, WriteConfig(sender="me@x.test"))
    with pytest.raises(InvalidArgumentError, match="no subject"):
        tool.execute(json.dumps({"to": ["a@y.test"], "body_markdown": "Hello"}))


def test_send_email_refuses_an_unparseable_address() -> None:
    tool, _ = gmail_tool_for({}, WriteConfig(sender="me@x.test"))
    with pytest.raises(InvalidArgumentError, match="not a valid email address"):
        tool.execute(json.dumps({"to": ["not-an-address"], "subject": "S", "body_markdown": "B"}))


def test_send_email_refuses_a_header_injecting_reply_context() -> None:
    """The forged `To:` arrives through a Message-ID somebody else wrote, which
    is exactly the attacker-reachable path."""
    message = json.loads(json.dumps(REPLY_MESSAGE))
    message["payload"]["headers"][0]["value"] = "<abc@provider>\r\nTo: victim@elsewhere.test"
    tool, _ = gmail_tool_for(
        {"/gmail/v1/users/me/messages/18f": message}, WriteConfig(sender="me@x.test")
    )
    with pytest.raises(InvalidArgumentError, match="in_reply_to contains a line break"):
        tool.execute(json.dumps({"body_markdown": "ok", "reply_to_message_id": "18f"}))


def test_send_email_refuses_an_empty_body() -> None:
    tool, _ = gmail_tool_for({}, WriteConfig(sender="me@x.test"))
    with pytest.raises(InvalidArgumentError, match="body is empty"):
        tool.execute(json.dumps({"to": ["a@y.test"], "subject": "S", "body_markdown": "  "}))


def test_normalised_addresses_are_what_the_payload_carries() -> None:
    tool, _ = gmail_tool_for({}, WriteConfig(sender="me@x.test"))
    result = tool.execute(
        json.dumps({"to": ["  Ines Duarte <ines@y.test>  "], "subject": "S", "body_markdown": "B"})
    )
    assert proposal_of(result).payload["to"] == ["Ines Duarte <ines@y.test>"]


# ----------------------------------------------------------------- notion --

NOTION_PAGE = {
    "id": PAGE_ID,
    "url": f"https://notion.so/{PAGE_ID}",
    "properties": {"title": {"type": "title", "title": [{"plain_text": "Launch plan"}]}},
}


def notion_tools_for(routes: dict[str, Any]) -> tuple[dict[str, Any], ReadOnlyUpstream]:
    upstream = ReadOnlyUpstream(routes)
    tools = {tool.name: tool for tool in notion_write_tools(notion_client(upstream))}
    return tools, upstream


def test_append_to_page_proposes_and_names_the_page() -> None:
    tools, upstream = notion_tools_for({f"/v1/pages/{PAGE_ID}": NOTION_PAGE})
    result = tools["notion_append_to_page"].execute(
        json.dumps({"page_id": PAGE_ID, "markdown": "## Update\n- one\n- two"})
    )
    proposal = proposal_of(result)

    assert upstream.methods == {"GET"}
    assert proposal.action == "notion.append_to_page"
    assert proposal.payload["page_title"] == "Launch plan"
    assert proposal.summary == 'append 3 blocks to the Notion page "Launch plan"'


def test_append_rejects_markdown_that_yields_no_blocks() -> None:
    tools, _ = notion_tools_for({f"/v1/pages/{PAGE_ID}": NOTION_PAGE})
    with pytest.raises(InvalidArgumentError, match="nothing to append"):
        tools["notion_append_to_page"].execute(json.dumps({"page_id": PAGE_ID, "markdown": "  "}))


def test_create_page_proposes_under_a_named_parent() -> None:
    tools, upstream = notion_tools_for({f"/v1/pages/{PAGE_ID}": NOTION_PAGE})
    result = tools["notion_create_page"].execute(
        json.dumps({"parent_page_id": PAGE_ID, "title": "Postmortem", "markdown": "Body."})
    )
    proposal = proposal_of(result)

    assert upstream.methods == {"GET"}
    assert proposal.payload["parent_title"] == "Launch plan"
    assert proposal.summary == 'create the Notion page "Postmortem" under "Launch plan"'


def test_create_page_rejects_a_blank_title() -> None:
    tools, _ = notion_tools_for({f"/v1/pages/{PAGE_ID}": NOTION_PAGE})
    with pytest.raises(InvalidArgumentError, match="no title"):
        tools["notion_create_page"].execute(
            json.dumps({"parent_page_id": PAGE_ID, "title": " ", "markdown": "Body."})
        )


# ----------------------------------------------------------- the contract --


def test_every_write_tool_is_marked_as_proposing() -> None:
    """The marker the registry and the system prompt both read before any tool
    has been called."""
    upstream = ReadOnlyUpstream({})
    built = [
        *jira_write_tools(jira_client(upstream)),
        *notion_write_tools(notion_client(upstream)),
        *gmail_write_tools(gmail_client(upstream), WriteConfig()),
    ]
    assert len(built) == 7
    for tool in built:
        assert callable(tool.proposes_write)


def test_a_draft_proposes_gmail_draft_with_the_same_message() -> None:
    upstream = ReadOnlyUpstream({})
    tools = gmail_write_tools(
        gmail_client(upstream), WriteConfig(sender="me@x.test", can_draft=True)
    )
    assert [t.name for t in tools] == ["gmail_send_email", "gmail_create_draft"]
    proposal = proposal_of(
        tools[1].execute(json.dumps({"to": ["a@y.test"], "subject": "Hi", "body_markdown": "x"}))
    )
    assert upstream.requests == []
    assert proposal.action == "gmail.draft"
    assert proposal.summary == 'save a draft email from me@x.test to a@y.test, subject "Hi"'
