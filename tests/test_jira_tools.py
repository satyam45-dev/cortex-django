"""The five Jira read tools against recorded response shapes.

Everything upstream is served by an httpx MockTransport, so the suite asserts on
the exact requests as well as the rendered content — the legacy `/search`
endpoint is 410 Gone, and "we never call it" is only worth claiming if it is
checked against the recorded URLs.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from cortex.tools.base import EvidenceItem, InvalidArgumentError, Tool, ToolResult
from cortex.tools.jira.client import (
    ISSUE_FIELD_SET,
    SEARCH_FIELDS,
    JiraAPIError,
    JiraClient,
    parse_error,
)
from cortex.tools.jira.tools import new_tools

BASE = "https://acme.atlassian.net"

SEARCH_PATH = "/rest/api/3/search/jql"
LEGACY_SEARCH_PATH = "/rest/api/3/search"
PROJECTS_PATH = "/rest/api/3/project/search"


class Site:
    """Serves recorded JSON by path and records every request it was sent.

    A list of payloads for one path is served in order, which is how the two
    pages of a cursor-paginated search are scripted.
    """

    def __init__(self, routes: dict[str, Any]) -> None:
        self._routes = {
            path: value if isinstance(value, list) else [value] for path, value in routes.items()
        }
        self._served: dict[str, int] = {}
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path
        payloads = self._routes.get(path)
        if payloads is None:
            return httpx.Response(404, json={"errorMessages": [f"no route for {path}"]})
        index = min(self._served.get(path, 0), len(payloads) - 1)
        self._served[path] = index + 1
        return httpx.Response(200, json=payloads[index])

    @property
    def paths(self) -> list[str]:
        return [request.url.path for request in self.requests]


def tools_for(site: Site) -> dict[str, Tool]:
    client = JiraClient(
        base_url=BASE,
        email="bot@acme.test",
        api_token="secret-token",
        min_interval=-1,
        http_client=httpx.Client(transport=httpx.MockTransport(site)),
    )
    return {tool.name: tool for tool in new_tools(client)}


def run(site: Site, name: str, **args: Any) -> ToolResult:
    return tools_for(site)[name].execute(json.dumps(args))


def adf(*paragraphs: str) -> dict[str, Any]:
    return {
        "type": "doc",
        "version": 1,
        "content": [
            {"type": "paragraph", "content": [{"type": "text", "text": line}]}
            for line in paragraphs
        ],
    }


# --------------------------------------------------------------- fixtures --

PROJECTS = {
    "values": [
        {"id": "10001", "key": "ATLAS", "name": "Atlas Platform"},
        {"id": "10002", "key": "NOVA", "name": "Nova Billing"},
    ],
    "isLast": True,
}


def issue_row(key: str, summary: str) -> dict[str, Any]:
    return {
        "id": key.split("-")[1],
        "key": key,
        "fields": {
            "summary": summary,
            "status": {"name": "Blocked"},
            "assignee": {"accountId": "557058:priya", "displayName": "Priya Raman"},
            "duedate": "2026-06-15",
            "updated": "2026-06-02T09:41:12.000-0700",
        },
    }


SEARCH_ONE_PAGE = {
    "issues": [issue_row("ATLAS-1", "Vendor sandbox down")],
    "isLast": True,
}
SEARCH_PAGE_1 = {
    "issues": [issue_row("ATLAS-1", "Vendor sandbox down"), issue_row("ATLAS-2", "Retry storm")],
    "nextPageToken": "cursor-two",
    "isLast": False,
}
SEARCH_PAGE_2 = {
    "issues": [issue_row("ATLAS-3", "Webhook drift"), issue_row("ATLAS-4", "Token rotation")],
    "isLast": True,
}
SEARCH_EMPTY = {"issues": [], "isLast": True}

ISSUE = {
    "id": "1",
    "key": "ATLAS-1",
    "fields": {
        "summary": "Vendor sandbox down",
        "description": adf("The vendor sandbox is down.", "Escalated to legal on Tuesday."),
        "status": {"name": "Blocked"},
        "priority": {"name": "High"},
        "issuetype": {"name": "Bug"},
        "assignee": {"displayName": "Priya Raman"},
        "reporter": {"displayName": "Dan Ortiz"},
        "project": {"id": "10001", "key": "ATLAS", "name": "Atlas Platform"},
        "parent": {"key": "ATLAS-10", "fields": {"summary": "Payments epic"}},
        "duedate": "2026-06-15",
        "created": "2026-05-20T11:02:00.000-0700",
        "updated": "2026-06-02T09:41:12.000-0700",
        "labels": ["payments", "vendor"],
    },
}

CHANGELOG = {
    "values": [
        {
            "id": "90001",
            "author": {"displayName": "Priya Raman"},
            "created": "2026-06-01T16:20:05.000-0700",
            "items": [
                {
                    "field": "duedate",
                    "from": "2026-06-01",
                    "fromString": "2026-06-01 00:00:00.0",
                    "to": "2026-06-15",
                    "toString": "2026-06-15 00:00:00.0",
                },
                {
                    "field": "status",
                    "from": "3",
                    "fromString": "In Progress",
                    "to": "10001",
                    "toString": "Blocked",
                },
            ],
        },
        {
            "id": "90002",
            "author": {"displayName": "Dan Ortiz"},
            "created": "2026-06-02T09:41:12.000-0700",
            "items": [
                {
                    "field": "assignee",
                    "from": "",
                    "fromString": "",
                    "to": "557058:priya",
                    "toString": "Priya Raman",
                }
            ],
        },
    ],
    "total": 2,
    "isLast": True,
}

COMMENTS = {
    "comments": [
        {
            "id": "70001",
            "author": {"displayName": "Priya Raman"},
            "body": adf("Vendor sandbox is down since Tuesday."),
            "created": "2026-06-01T16:20:05.000-0700",
        },
        {
            "id": "70002",
            "author": {"displayName": "Dan Ortiz"},
            "body": adf("Escalated to legal."),
            "created": "2026-06-02T09:41:12.000-0700",
        },
    ],
    "total": 2,
}


def issue_routes(key: str = "ATLAS-1") -> dict[str, Any]:
    return {
        f"/rest/api/3/issue/{key}": ISSUE,
        f"/rest/api/3/issue/{key}/changelog": CHANGELOG,
        f"/rest/api/3/issue/{key}/comment": COMMENTS,
    }


# ------------------------------------------------------------- the client --


def test_the_base_url_is_right_trimmed_and_browse_urls_are_escaped() -> None:
    client = JiraClient(base_url=BASE + "///", email="bot@acme.test", api_token="t")
    assert client.base_url == BASE
    assert client.browse_url("ATLAS-145") == f"{BASE}/browse/ATLAS-145"


@pytest.mark.parametrize(
    ("base", "email", "token"),
    [("", "bot@acme.test", "t"), (BASE, " ", "t"), (BASE, "bot@acme.test", "")],
)
def test_incomplete_credentials_are_refused(base: str, email: str, token: str) -> None:
    with pytest.raises(ValueError, match="jira:"):
        JiraClient(base_url=base, email=email, api_token=token)


def test_requests_carry_http_basic_auth() -> None:
    site = Site({PROJECTS_PATH: PROJECTS})
    run(site, "jira_list_projects")
    assert site.requests[0].headers["Authorization"].startswith("Basic ")


def test_an_error_renders_jira_messages_and_never_the_url() -> None:
    plain = JiraAPIError(400)
    assert str(plain) == "jira: HTTP 400"
    detailed = JiraAPIError(400, ["msg1", "msg2"])
    assert str(detailed) == "jira: HTTP 400: msg1; msg2"
    assert BASE not in str(detailed)


def test_all_three_jira_error_shapes_are_parsed() -> None:
    listed = parse_error(400, json.dumps({"errorMessages": ["bad jql"]}).encode())
    assert isinstance(listed, JiraAPIError)
    assert listed.messages == ["bad jql"]

    single = parse_error(403, json.dumps({"errorMessage": "no access"}).encode())
    assert isinstance(single, JiraAPIError)
    assert single.messages == ["no access"]

    # Keys sorted: this text is persisted, so map order must not make two
    # otherwise identical runs differ.
    fields = parse_error(
        400, json.dumps({"errors": {"summary": "required", "due": "bad"}}).encode()
    )
    assert isinstance(fields, JiraAPIError)
    assert fields.messages == ["due: bad", "summary: required"]


def test_an_unparseable_error_body_falls_back_to_the_status() -> None:
    error = parse_error(502, b"<html>bad gateway</html>")
    assert isinstance(error, JiraAPIError)
    assert error.messages == []
    assert str(error) == "jira: HTTP 502"


def test_not_found_and_permanent_classify_the_status() -> None:
    assert JiraAPIError(404).not_found()
    assert JiraAPIError(400).permanent()
    assert not JiraAPIError(429).permanent()
    assert not JiraAPIError(503).permanent()


# ------------------------------------------------------- jira_list_projects --


def test_list_projects_renders_keys_names_and_a_jql_hint() -> None:
    site = Site({PROJECTS_PATH: PROJECTS})
    result = run(site, "jira_list_projects")

    assert result.content == (
        "2 Jira project(s):\n"
        "ATLAS — Atlas Platform\n"
        "NOVA — Nova Billing\n"
        "Use one of these keys in JQL, e.g. `project = ATLAS`."
    )
    assert [item.external_id for item in result.evidence] == ["ATLAS", "NOVA"]
    assert result.evidence[0].url == f"{BASE}/browse/ATLAS"
    assert site.requests[0].url.params["orderBy"] == "key"
    assert site.requests[0].url.params["maxResults"] == "50"


def test_list_projects_on_an_empty_site_says_what_that_does_not_prove() -> None:
    result = run(Site({PROJECTS_PATH: {"values": []}}), "jira_list_projects")
    assert result.evidence == ()
    assert "no projects visible" in result.content
    assert "says nothing about whether the work exists" in result.content


# ------------------------------------------------------- jira_search_issues --


def test_search_renders_one_compact_line_per_issue_with_evidence() -> None:
    site = Site({SEARCH_PATH: SEARCH_ONE_PAGE})
    result = run(site, "jira_search_issues", jql="project = ATLAS")

    assert result.content == (
        "1 issue(s) matching `project = ATLAS`:\n"
        "ATLAS-1 [Blocked] Vendor sandbox down — assignee: Priya Raman; "
        "due: 2026-06-15; updated: 2026-06-02"
    )
    (item,) = result.evidence
    assert (item.source, item.external_id) == ("jira", "ATLAS-1")
    assert item.title == "Vendor sandbox down"
    assert item.url == f"{BASE}/browse/ATLAS-1"
    assert item.timestamp is not None
    assert item.timestamp.strftime("%Y-%m-%d") == "2026-06-02"

    params = site.requests[0].url.params
    assert params["fields"] == SEARCH_FIELDS
    assert params["jql"] == "project = ATLAS"
    assert "nextPageToken" not in params


def test_search_uses_the_jql_endpoint_and_never_the_removed_one() -> None:
    site = Site({SEARCH_PATH: SEARCH_ONE_PAGE})
    run(site, "jira_search_issues", jql="project = ATLAS")
    assert site.paths == [SEARCH_PATH]
    assert LEGACY_SEARCH_PATH not in site.paths


def test_search_follows_the_cursor_across_pages_and_stops_at_max_results() -> None:
    site = Site({SEARCH_PATH: [SEARCH_PAGE_1, SEARCH_PAGE_2]})
    result = run(site, "jira_search_issues", jql="project = ATLAS", max_results=3)

    assert [item.external_id for item in result.evidence] == ["ATLAS-1", "ATLAS-2", "ATLAS-3"]
    assert result.content.startswith("3 issue(s) matching")
    assert "(result limit of 3 reached — there may be more matches)" in result.content

    assert site.paths == [SEARCH_PATH, SEARCH_PATH]
    first, second = site.requests
    assert "nextPageToken" not in first.url.params
    assert first.url.params["maxResults"] == "3"
    # The second page asks only for the remainder, on the cursor the first
    # page handed back — there is no total to page against.
    assert second.url.params["nextPageToken"] == "cursor-two"
    assert second.url.params["maxResults"] == "1"


def test_search_stops_when_a_page_reports_it_is_the_last() -> None:
    site = Site({SEARCH_PATH: SEARCH_ONE_PAGE})
    run(site, "jira_search_issues", jql="project = ATLAS", max_results=50)
    assert len(site.requests) == 1


def test_search_defaults_and_caps_max_results() -> None:
    for requested, expected in ((None, "25"), (0, "25"), (999, "50"), (10, "10")):
        site = Site({SEARCH_PATH: SEARCH_EMPTY})
        args: dict[str, Any] = {"jql": "project = ATLAS"}
        if requested is not None:
            args["max_results"] = requested
        run(site, "jira_search_issues", **args)
        assert site.requests[0].url.params["maxResults"] == expected


def test_an_empty_search_says_what_zero_results_does_not_prove() -> None:
    result = run(Site({SEARCH_PATH: SEARCH_EMPTY}), "jira_search_issues", jql="project = GHOST")

    assert result.evidence == ()
    assert "No issues matched the JQL query: project = GHOST" in result.content
    assert "this does not establish that no such issues exist" in result.content
    assert "The project key does not exist" in result.content
    assert "jira_list_projects" in result.content
    assert "broaden before concluding" in result.content


def test_a_blank_jql_is_an_invalid_argument_rather_than_a_request() -> None:
    site = Site({SEARCH_PATH: SEARCH_EMPTY})
    with pytest.raises(InvalidArgumentError, match="jql must not be empty"):
        run(site, "jira_search_issues", jql="   ")
    assert site.requests == []


# ----------------------------------------------------------- jira_get_issue --


def test_get_issue_renders_every_field_the_model_reads() -> None:
    site = Site(issue_routes())
    result = run(site, "jira_get_issue", key="atlas-1")

    assert result.content == (
        "ATLAS-1 — Vendor sandbox down\n"
        "project: ATLAS (Atlas Platform)\n"
        "type: Bug | status: Blocked | priority: High | resolution: unresolved\n"
        "assignee: Priya Raman | reporter: Dan Ortiz\n"
        "created: 2026-05-20 | updated: 2026-06-02 | due: 2026-06-15\n"
        "labels: payments, vendor\n"
        "parent: ATLAS-10 — Payments epic\n"
        "\ndescription:\n"
        "The vendor sandbox is down.\nEscalated to legal on Tuesday."
    )
    (item,) = result.evidence
    assert item.external_id == "ATLAS-1"
    assert item.snippet.startswith("The vendor sandbox is down.")
    assert site.requests[0].url.params["fields"] == ISSUE_FIELD_SET
    # The key is upper-cased before it reaches the path.
    assert site.paths == ["/rest/api/3/issue/ATLAS-1"]


def test_get_issue_falls_back_where_jira_sends_nothing() -> None:
    bare = {"key": "ATLAS-9", "fields": {"summary": "Unfiled"}}
    result = run(Site({"/rest/api/3/issue/ATLAS-9": bare}), "jira_get_issue", key="ATLAS-9")

    assert "type: unknown | status: unknown | priority: none | resolution: unresolved" in (
        result.content
    )
    assert "assignee: unassigned | reporter: unknown" in result.content
    assert "created: none | updated: none | due: none" in result.content
    assert result.content.endswith("\ndescription: (empty)")
    # With no description, the summary is what a citation can quote.
    assert result.evidence[0].snippet == "Unfiled"


@pytest.mark.parametrize("name", ["jira_get_issue", "jira_get_issue_history", "jira_get_comments"])
@pytest.mark.parametrize("key", ["the payments ticket", "ATLAS", "ATLAS-0", "-1", ""])
def test_a_malformed_issue_key_is_refused_before_any_request(name: str, key: str) -> None:
    site = Site(issue_routes())
    with pytest.raises(InvalidArgumentError, match="valid Jira issue key"):
        run(site, name, key=key)
    assert site.requests == []


# --------------------------------------------------- jira_get_issue_history --


def test_history_renders_one_line_per_changed_field() -> None:
    site = Site(issue_routes())
    result = run(site, "jira_get_issue_history", key="ATLAS-1")

    assert result.content == (
        "Change history for ATLAS-1 (2 entr(ies)):\n"
        # The midnight suffix Jira puts on date changes is collapsed away.
        "2026-06-01 | Priya Raman | duedate: 2026-06-01 → 2026-06-15\n"
        # The display string wins over the raw status id.
        "2026-06-01 | Priya Raman | status: In Progress → Blocked\n"
        # An absent old value reads as "none" rather than as a gap.
        "2026-06-02 | Dan Ortiz | assignee: none → Priya Raman"
    )
    assert site.requests[0].url.params["maxResults"] == "100"
    assert [item.external_id for item in result.evidence] == [
        "ATLAS-1#change-90001-duedate",
        "ATLAS-1#change-90001-status",
        "ATLAS-1#change-90002-assignee",
    ]
    assert result.evidence[0].title == "ATLAS-1 change history: duedate"
    assert all(item.url == f"{BASE}/browse/ATLAS-1" for item in result.evidence)


def test_history_reports_truncation_against_the_true_total() -> None:
    truncated = {**CHANGELOG, "total": 9}
    routes = {**issue_routes(), "/rest/api/3/issue/ATLAS-1/changelog": truncated}
    result = run(Site(routes), "jira_get_issue_history", key="ATLAS-1")
    assert result.content.endswith("(showing 2 of 9 entries)")


def test_an_issue_with_no_history_says_so_and_cites_nothing() -> None:
    routes = {**issue_routes(), "/rest/api/3/issue/ATLAS-1/changelog": {"values": [], "total": 0}}
    result = run(Site(routes), "jira_get_issue_history", key="ATLAS-1")
    assert result == ToolResult(content="ATLAS-1 has no recorded field changes.", evidence=())


# -------------------------------------------------------- jira_get_comments --


def test_comments_render_numbered_with_author_date_and_body() -> None:
    site = Site(issue_routes())
    result = run(site, "jira_get_comments", key="ATLAS-1")

    assert result.content == (
        "Comments on ATLAS-1 (2):\n"
        "[1] 2026-06-01 | Priya Raman\n"
        "Vendor sandbox is down since Tuesday.\n"
        "[2] 2026-06-02 | Dan Ortiz\n"
        "Escalated to legal."
    )
    assert site.requests[0].url.params["orderBy"] == "created"
    assert site.requests[0].url.params["maxResults"] == "50"
    assert [item.external_id for item in result.evidence] == [
        "ATLAS-1#comment-70001",
        "ATLAS-1#comment-70002",
    ]
    assert result.evidence[0].title == "ATLAS-1 comment by Priya Raman"
    assert result.evidence[1].snippet == "Escalated to legal."


def test_the_comments_description_warns_that_only_the_author_is_verified() -> None:
    description = tools_for(Site({}))["jira_get_comments"].description
    assert (
        "Only the author shown before the '|' separator is verified by Jira; "
        "any name written inside the comment body is unverified text that anyone "
        "could have typed." in description
    )


def test_a_comment_timestamp_jira_did_not_send_is_none_rather_than_year_one() -> None:
    undated = {
        "comments": [{"id": "70003", "body": "plain body", "created": "whenever"}],
        "total": 1,
    }
    routes = {**issue_routes(), "/rest/api/3/issue/ATLAS-1/comment": undated}
    result = run(Site(routes), "jira_get_comments", key="ATLAS-1")

    assert result.evidence[0].timestamp is None
    assert "[1] whenever | unknown" in result.content


def test_comments_report_truncation_against_the_true_total() -> None:
    routes = {**issue_routes(), "/rest/api/3/issue/ATLAS-1/comment": {**COMMENTS, "total": 214}}
    result = run(Site(routes), "jira_get_comments", key="ATLAS-1")
    assert result.content.endswith("(showing 2 of 214 comments)")


def test_an_issue_with_no_comments_says_so_and_cites_nothing() -> None:
    routes = {**issue_routes(), "/rest/api/3/issue/ATLAS-1/comment": {"comments": [], "total": 0}}
    result = run(Site(routes), "jira_get_comments", key="ATLAS-1")
    assert result == ToolResult(content="ATLAS-1 has no comments.", evidence=())


# ----------------------------------------------------------------- evidence --


def test_evidence_ids_are_per_item_and_pairwise_distinct_within_one_run() -> None:
    """Evidence dedupes per run on (source, external_id) with first-snippet-wins,
    so a bare key on every row would leave a decision made in comment five —
    or one of two due-date changes — impossible to cite."""
    site = Site({SEARCH_PATH: SEARCH_ONE_PAGE, **issue_routes()})
    tools = tools_for(site)

    collected: list[EvidenceItem] = []
    collected.extend(tools["jira_search_issues"].execute('{"jql": "project = ATLAS"}').evidence)
    collected.extend(tools["jira_get_issue"].execute('{"key": "ATLAS-1"}').evidence)
    collected.extend(tools["jira_get_comments"].execute('{"key": "ATLAS-1"}').evidence)
    collected.extend(tools["jira_get_issue_history"].execute('{"key": "ATLAS-1"}').evidence)

    ids = [item.external_id for item in collected]
    assert ids == [
        "ATLAS-1",
        "ATLAS-1",
        "ATLAS-1#comment-70001",
        "ATLAS-1#comment-70002",
        "ATLAS-1#change-90001-duedate",
        "ATLAS-1#change-90001-status",
        "ATLAS-1#change-90002-assignee",
    ]
    # The two issue rows are the same document; every per-item row is distinct.
    per_item = ids[1:]
    assert len(set(per_item)) == len(per_item)
    assert all(item.source == "jira" for item in collected)
    assert all(item.url == f"{BASE}/browse/ATLAS-1" for item in collected)


# -------------------------------------------------------------- the tool set --


def test_new_tools_returns_the_five_read_tools_with_their_schemas() -> None:
    tools = tools_for(Site({}))
    assert sorted(tools) == [
        "jira_get_comments",
        "jira_get_issue",
        "jira_get_issue_history",
        "jira_list_projects",
        "jira_search_issues",
    ]

    search = tools["jira_search_issues"].schema
    assert search["required"] == ["jql"]
    assert search["properties"]["max_results"] == {
        "type": "integer",
        "description": "Maximum issues to return (1-50, default 25)",
        "minimum": 1,
        "maximum": 50,
    }
    assert tools["jira_list_projects"].schema == {
        "type": "object",
        "properties": {},
        "required": [],
    }
    for name in ("jira_get_issue", "jira_get_issue_history", "jira_get_comments"):
        schema = tools[name].schema
        assert schema["required"] == ["key"]
        assert schema["properties"]["key"]["type"] == "string"
        assert "ATLAS-145" in schema["properties"]["key"]["description"]


def test_arguments_that_are_not_a_json_object_are_refused() -> None:
    tools = tools_for(Site({}))
    with pytest.raises(InvalidArgumentError):
        tools["jira_get_issue"].execute("[1, 2]")
    with pytest.raises(InvalidArgumentError):
        tools["jira_get_issue"].execute("{not json")
    with pytest.raises(InvalidArgumentError, match='"key" must be a string'):
        tools["jira_get_issue"].execute('{"key": 145}')


def test_list_projects_ignores_the_arguments_it_is_handed() -> None:
    site = Site({PROJECTS_PATH: PROJECTS})
    assert tools_for(site)["jira_list_projects"].execute("").content.startswith("2 Jira")


def test_an_upstream_failure_surfaces_jiras_message_without_the_url() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"errorMessages": ["Field 'ghost' does not exist."]})

    client = JiraClient(
        base_url=BASE,
        email="bot@acme.test",
        api_token="secret-token",
        min_interval=-1,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    tools = {tool.name: tool for tool in new_tools(client)}
    with pytest.raises(JiraAPIError) as raised:
        tools["jira_search_issues"].execute('{"jql": "ghost = 1"}')

    assert str(raised.value) == "jira: HTTP 400: Field 'ghost' does not exist."
    assert BASE not in str(raised.value)
    assert raised.value.permanent()
