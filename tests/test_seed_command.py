"""`manage.py seed` against mocked Jira, Notion and Gmail sites.

Nothing here reaches the network: each source is served by a stateful
`httpx.MockTransport` that remembers what was written, which is what makes
"running it twice creates nothing the second time" assertable rather than
asserted. The fake sites also carry a project and a label that are *not* ours,
so "the seeder never writes outside the fixtures" is checked against the
recorded requests.
"""

from __future__ import annotations

import base64
import io
import json
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import pytest
from django.core.management import call_command
from django.core.management.base import CommandError
from django.test import override_settings

from cortex.management.commands import seed as seed_command
from cortex.seeding import SeedError, read_fixture
from cortex.seeding.gmail import (
    LABEL_INBOX,
    MessageFixture,
    build_rfc5322,
    label_in_scope,
    load_mailbox,
    seed_gmail,
)
from cortex.seeding.jira import (
    IssueFixture,
    JiraWriter,
    load_company,
    load_issues,
    owner_labels,
    seed_jira,
)
from cortex.seeding.notion import load_pages, markdown_to_blocks, seed_notion
from cortex.tools.gmail import GmailClient
from cortex.tools.jira import JiraClient
from cortex.tools.notion import NotionClient

JIRA_BASE = "https://vantage.atlassian.test"
NOTION_BASE = "https://notion.test"
GMAIL_BASE = "https://gmail.test"

PARENT_PAGE_ID = "3c34fab12b9b80d68cfbc64d5b8cebe0"
MAILBOX = "demo.operator@example.test"
# A project on the site that is not ours and must never be written to.
FOREIGN_PROJECT = "KAN"
FIXTURE_LABEL = "Vantage Labs"


@dataclass
class Recorded:
    method: str
    path: str
    query: str
    body: Any


class FakeSite:
    """Records every request and answers from in-memory state."""

    def __init__(self) -> None:
        self.requests: list[Recorded] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body: Any = None
        if request.content:
            try:
                body = json.loads(request.content)
            except ValueError:
                body = request.content.decode("utf-8", "replace")
        self.requests.append(
            Recorded(request.method, request.url.path, str(request.url.query, "utf-8"), body)
        )
        return self.route(request, body)

    def route(self, request: httpx.Request, body: Any) -> httpx.Response:
        raise NotImplementedError

    @property
    def writes(self) -> list[Recorded]:
        return [r for r in self.requests if r.method in {"POST", "PUT", "PATCH", "DELETE"}]

    def creates(self) -> list[Recorded]:
        """The requests that bring something new into existence."""
        raise NotImplementedError

    def reset(self) -> None:
        self.requests.clear()

    def mentions(self, needle: str) -> list[Recorded]:
        return [
            r
            for r in self.requests
            if needle in r.path or needle in r.query or needle in json.dumps(r.body)
        ]


# --------------------------------------------------------------------- jira --


class FakeJira(FakeSite):
    """A Jira site with a pre-existing project that is not ours."""

    def __init__(self) -> None:
        super().__init__()
        # project key -> {issue key: {"summary", "duedate", "status", "comments",
        # "labels", "description"}}
        self.projects: dict[str, dict[str, dict[str, Any]]] = {
            FOREIGN_PROJECT: {
                "KAN-1": {"summary": "Somebody else's ticket", "labels": [], "comments": []}
            }
        }
        self._counters: dict[str, int] = {}

    def route(self, request: httpx.Request, body: Any) -> httpx.Response:
        path = request.url.path
        method = request.method

        if path == "/rest/api/3/myself":
            return httpx.Response(200, json={"accountId": "acc-1", "displayName": "Demo Bot"})
        if path.startswith("/rest/api/3/project/search"):
            return httpx.Response(200, json={"values": [], "isLast": True})
        if path.startswith("/rest/api/3/project/"):
            key = path.rsplit("/", 1)[-1]
            if key not in self.projects:
                return httpx.Response(404, json={"errorMessages": [f"No project {key}"]})
            return httpx.Response(200, json={"id": "1", "key": key, "name": key.title()})
        if path == "/rest/api/3/project" and method == "POST":
            key = str(body["key"])
            self.projects.setdefault(key, {})
            return httpx.Response(201, json={"id": "2", "key": key})
        if path == "/rest/api/3/search/jql":
            return self._search(str(request.url.params.get("jql", "")))
        if path == "/rest/api/3/issue" and method == "POST":
            return self._create_issue(body)
        if path.endswith("/transitions"):
            return self._transitions(path, method, body)
        if path.endswith("/comment") and method == "POST":
            key = path.split("/")[-2]
            self._issue(key)["comments"].append(body)
            return httpx.Response(201, json={"id": "c1"})
        if method == "PUT" and path.startswith("/rest/api/3/issue/"):
            key = path.rsplit("/", 1)[-1]
            self._issue(key)["duedate"] = body["fields"]["duedate"]
            return httpx.Response(204)
        return httpx.Response(404, json={"errorMessages": [f"no route for {method} {path}"]})

    def _issue(self, key: str) -> dict[str, Any]:
        project = key.split("-")[0]
        return self.projects[project][key]

    def _search(self, jql: str) -> httpx.Response:
        key = jql.split("=", 1)[-1].strip().split(" ")[0]
        issues = [
            {"key": issue_key, "fields": {"summary": record["summary"]}}
            for issue_key, record in self.projects.get(key, {}).items()
        ]
        return httpx.Response(200, json={"issues": issues, "isLast": True})

    def _create_issue(self, body: Mapping[str, Any]) -> httpx.Response:
        fields = body["fields"]
        key = fields["project"]["key"]
        self._counters[key] = self._counters.get(key, 0) + 1
        issue_key = f"{key}-{self._counters[key]}"
        self.projects.setdefault(key, {})[issue_key] = {
            "summary": fields["summary"],
            "description": fields.get("description"),
            "labels": fields.get("labels", []),
            "duedate": fields.get("duedate", ""),
            "status": "To Do",
            "comments": [],
        }
        return httpx.Response(201, json={"id": "1", "key": issue_key})

    def _transitions(self, path: str, method: str, body: Any) -> httpx.Response:
        key = path.split("/")[-2]
        if method == "GET":
            return httpx.Response(
                200,
                json={
                    "transitions": [
                        {"id": "11", "name": "Start progress", "to": {"name": "In Progress"}},
                        {"id": "31", "name": "Mark done", "to": {"name": "Done"}},
                    ]
                },
            )
        self._issue(key)["status"] = {"11": "In Progress", "31": "Done"}[body["transition"]["id"]]
        return httpx.Response(204)

    def creates(self) -> list[Recorded]:
        return [
            r
            for r in self.requests
            if r.method == "POST" and r.path in {"/rest/api/3/issue", "/rest/api/3/project"}
        ]


def jira_client(site: FakeJira) -> JiraClient:
    return JiraClient(
        base_url=JIRA_BASE,
        email="bot@vantage.test",
        api_token="secret",
        min_interval=-1,
        http_client=httpx.Client(transport=httpx.MockTransport(site)),
    )


# ------------------------------------------------------------------- notion --


class FakeNotion(FakeSite):
    def __init__(self) -> None:
        super().__init__()
        # parent id -> list of {"id", "title"}
        self.children: dict[str, list[dict[str, str]]] = {}
        self._next = 0

    def route(self, request: httpx.Request, body: Any) -> httpx.Response:
        path = request.url.path
        if path.startswith("/v1/pages/") and request.method == "GET":
            return httpx.Response(
                200,
                json={
                    "id": path.rsplit("/", 1)[-1],
                    "properties": {
                        "title": {"type": "title", "title": [{"plain_text": "Vantage Labs"}]}
                    },
                },
            )
        if path == "/v1/pages" and request.method == "POST":
            return self._create(body)
        if path.endswith("/children") and request.method == "GET":
            parent = path.split("/")[3]
            results = [
                {
                    "id": child["id"],
                    "type": "child_page",
                    "child_page": {"title": child["title"]},
                    "has_children": False,
                }
                for child in self.children.get(parent, [])
            ]
            return httpx.Response(200, json={"results": results, "has_more": False})
        if path.endswith("/children") and request.method == "PATCH":
            return httpx.Response(200, json={"results": []})
        return httpx.Response(404, json={"code": "object_not_found", "message": path})

    def _create(self, body: Mapping[str, Any]) -> httpx.Response:
        self._next += 1
        page_id = f"{self._next:032x}"
        parent = body["parent"]["page_id"]
        title = "".join(span["text"]["content"] for span in body["properties"]["title"]["title"])
        self.children.setdefault(parent, []).append({"id": page_id, "title": title})
        return httpx.Response(200, json={"id": page_id, "url": f"https://notion.test/{page_id}"})

    def creates(self) -> list[Recorded]:
        return [r for r in self.requests if r.method == "POST" and r.path == "/v1/pages"]


def notion_client(site: FakeNotion) -> NotionClient:
    return NotionClient(
        token="secret-token",
        base_url=NOTION_BASE,
        min_interval=-1,
        http_client=httpx.Client(transport=httpx.MockTransport(site)),
    )


# -------------------------------------------------------------------- gmail --


class FixedToken:
    def access_token(self) -> str:
        return "access-token"


@dataclass
class StoredMessage:
    id: str
    subject: str
    body: str
    label_ids: list[str]
    headers: dict[str, str] = field(default_factory=dict)


class FakeGmail(FakeSite):
    def __init__(self, *, labels: list[dict[str, str]] | None = None) -> None:
        super().__init__()
        self.labels: list[dict[str, str]] = list(
            labels or [{"id": "Label_7", "name": "Personal banking"}]
        )
        self.messages: list[StoredMessage] = []
        self._next = 0

    def route(self, request: httpx.Request, body: Any) -> httpx.Response:
        path = request.url.path
        method = request.method
        if path == "/gmail/v1/users/me/profile":
            return httpx.Response(200, json={"emailAddress": MAILBOX})
        if path == "/gmail/v1/users/me/labels":
            if method == "GET":
                return httpx.Response(200, json={"labels": self.labels})
            self.labels.append({"id": "Label_new", "name": body["name"]})
            return httpx.Response(200, json=self.labels[-1])
        if path == "/gmail/v1/users/me/messages" and method == "GET":
            return self._search(str(request.url.params.get("q", "")))
        if path == "/gmail/v1/users/me/messages" and method == "POST":
            return self._insert(body)
        if path.startswith("/gmail/v1/users/me/messages/"):
            return self._get(path.rsplit("/", 1)[-1])
        return httpx.Response(404, json={"error": {"message": path}})

    def _search(self, query: str) -> httpx.Response:
        if 'subject:"' in query:
            wanted = query.split('subject:"', 1)[1].rsplit('"', 1)[0].casefold()
            hits = [m for m in self.messages if m.subject.casefold() == wanted]
        else:
            needle = query.casefold()
            hits = [m for m in self.messages if needle in (m.subject + m.body).casefold()]
        return httpx.Response(200, json={"messages": [{"id": m.id} for m in hits]})

    def _insert(self, body: Mapping[str, Any]) -> httpx.Response:
        raw = base64.urlsafe_b64decode(body["raw"]).decode()
        headers_text, _, message_body = raw.partition("\r\n\r\n")
        headers = dict(
            (line.split(": ", 1)[0], line.split(": ", 1)[1])
            for line in headers_text.split("\r\n")
            if ": " in line
        )
        self._next += 1
        stored = StoredMessage(
            id=f"msg{self._next}",
            subject=headers.get("Subject", ""),
            body=message_body,
            label_ids=list(body.get("labelIds", [])),
            headers=headers,
        )
        self.messages.append(stored)
        return httpx.Response(200, json={"id": stored.id, "labelIds": stored.label_ids})

    def _get(self, message_id: str) -> httpx.Response:
        for message in self.messages:
            if message.id == message_id:
                return httpx.Response(
                    200,
                    json={
                        "id": message.id,
                        "labelIds": message.label_ids,
                        "payload": {
                            "headers": [
                                {"name": name, "value": value}
                                for name, value in message.headers.items()
                            ]
                        },
                    },
                )
        return httpx.Response(404, json={"error": {"message": "not found"}})

    def creates(self) -> list[Recorded]:
        return [
            r
            for r in self.requests
            if r.method == "POST"
            and r.path in {"/gmail/v1/users/me/messages", "/gmail/v1/users/me/labels"}
        ]


def gmail_client(site: FakeGmail) -> GmailClient:
    return GmailClient(
        token_source=FixedToken(),
        allow_unscoped=True,
        base_url=GMAIL_BASE,
        min_interval=-1,
        http_client=httpx.Client(transport=httpx.MockTransport(site)),
    )


# ----------------------------------------------------------------- fixtures --

COMPANY = {
    "company": "Vantage Labs",
    "description": "A test company.",
    "people": [{"name": "Priya Raman", "role": "Staff Engineer", "team": "Atlas"}],
    "projects": [
        {"key": "ATLAS", "name": "Atlas", "description": "Payments.", "lead": "Priya Raman"}
    ],
}

ISSUES = [
    {
        "project": "ATLAS",
        "type": "Story",
        "summary": "Integrate refunds API with the provider sandbox",
        "description": "Wire up refunds.\nOwner: Priya Raman. Blocks the launch.",
        "owner": "Priya Raman",
        "priority": "Highest",
        "labels": ["refunds", "blocked"],
        "due_date": "2026-06-15",
        "due_date_changes": ["2026-07-10", "2026-08-07"],
        "transitions": ["In Progress"],
        "comments": [
            {"author": "Priya Raman", "body": "Blocked on the provider sandbox."},
            {"author": "Marcus Whitfield", "body": "Moving the due date out again."},
        ],
    },
    {
        "project": "ATLAS",
        "type": "Task",
        "summary": "Refund reconciliation nightly job",
        "description": "Nightly reconciliation.\nOwner: Aisha Okonkwo.",
        "owner": "Aisha Okonkwo",
        "priority": "High",
        "labels": ["refunds"],
        "due_date": "2026-06-22",
        "due_date_changes": [],
        "transitions": [],
        "comments": [],
    },
]

NOTION = {
    "note": "Test pages.",
    "pages": [
        {"title": "Atlas Q2 Plan", "body": "## Goal\n\nLaunch on **2026-06-30**.\n\n- Refunds\n"},
        {"title": "Atlas Retro", "body": "The notice arrived by email.\n"},
    ],
}

GMAIL = {
    "note": "Test messages.",
    "label": FIXTURE_LABEL,
    "probe": "Nordwind",
    "messages": [
        {
            "from": "Ines Brandt <ines.brandt@nordwindpayments.example>",
            "to": "{{me}}",
            "cc": "Marcus Whitfield <marcus@vantagelabs.example>",
            "subject": "Nordwind v3 refunds sandbox has slipped",
            "date": "2026-06-08T08:47:00+02:00",
            "body": "The v3 refunds sandbox will not be ready before August.",
        },
        {
            "from": "Julian Vega <julian@vantagelabs.example>",
            "to": "{{me}}",
            "subject": "Postgres 16 maintenance window",
            "date": "2026-05-06T16:40:00+02:00",
            "body": "Two short failovers on Saturday.",
        },
    ],
}


@pytest.fixture
def fixtures(tmp_path: Path) -> Path:
    directory = tmp_path / "fixtures"
    directory.mkdir()
    for name, payload in (
        ("company.json", COMPANY),
        ("issues.json", ISSUES),
        ("notion.json", NOTION),
        ("gmail.json", GMAIL),
    ):
        (directory / name).write_text(json.dumps(payload))
    return directory


@pytest.fixture
def sites(monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[FakeJira, FakeNotion, FakeGmail]]:
    """The three fake sites, wired into the command's client factories."""
    jira, notion, gmail = FakeJira(), FakeNotion(), FakeGmail()
    monkeypatch.setattr(seed_command, "build_jira_client", lambda: jira_client(jira))
    monkeypatch.setattr(seed_command, "build_notion_client", lambda: notion_client(notion))
    monkeypatch.setattr(seed_command, "build_gmail_client", lambda: gmail_client(gmail))
    yield jira, notion, gmail


def run_seed(fixtures: Path, *args: str) -> str:
    out = io.StringIO()
    call_command("seed", "--confirm", "--fixtures", str(fixtures), *args, stdout=out)
    return out.getvalue()


SEED_SETTINGS = {
    "JIRA_BASE_URL": JIRA_BASE,
    "JIRA_EMAIL": "bot@vantage.test",
    "JIRA_API_TOKEN": "secret",
    "JIRA_PROJECTS": ["ATLAS"],
    "NOTION_PARENT_PAGE_ID": PARENT_PAGE_ID,
    "GMAIL_QUERY_SCOPE": "label:vantage-labs",
    "DEMO_JIRA": True,
    "DEMO_NOTION": True,
    "DEMO_GMAIL": True,
}


# -------------------------------------------------------------------- tests --


def test_refuses_without_confirm(fixtures: Path, sites: tuple[FakeJira, ...]) -> None:
    """The one guard that cannot be forgotten: every write is irreversible."""
    with pytest.raises(CommandError, match="--confirm"):
        call_command("seed", "--fixtures", str(fixtures), stdout=io.StringIO())
    assert sites[0].requests == []


@override_settings(**SEED_SETTINGS)
def test_second_run_issues_no_creates(
    fixtures: Path, sites: tuple[FakeJira, FakeNotion, FakeGmail]
) -> None:
    """Idempotence, the property the whole command is shaped around."""
    jira, notion, gmail = sites
    run_seed(fixtures)
    assert len(jira.creates()) == 3  # one project, two issues
    assert len(notion.creates()) == 2
    assert len(gmail.creates()) == 3  # the label, then two messages

    for site in sites:
        site.reset()
    output = run_seed(fixtures)

    assert jira.creates() == []
    assert notion.creates() == []
    assert gmail.creates() == []
    assert jira.writes == []
    assert "already exists" in output


@override_settings(**SEED_SETTINGS)
def test_never_writes_to_a_project_outside_the_fixture_set(
    fixtures: Path, sites: tuple[FakeJira, FakeNotion, FakeGmail]
) -> None:
    """The site's own project must survive the seed untouched."""
    jira = sites[0]
    run_seed(fixtures, "--source", "jira")

    assert jira.mentions(FOREIGN_PROJECT) == []
    assert jira.projects[FOREIGN_PROJECT] == {
        "KAN-1": {"summary": "Somebody else's ticket", "labels": [], "comments": []}
    }


def test_the_guard_refuses_a_foreign_project_key() -> None:
    """The structural half of the same property, independent of any fixture."""
    writer = JiraWriter(jira_client(FakeJira()), {"ATLAS"})
    with pytest.raises(SeedError, match=FOREIGN_PROJECT):
        writer.create_issue(IssueFixture(project=FOREIGN_PROJECT, summary="Not ours"))
    with pytest.raises(SeedError, match=FOREIGN_PROJECT):
        writer.add_comment(f"{FOREIGN_PROJECT}-1", "not ours either")


@override_settings(**SEED_SETTINGS)
def test_refuses_fixtures_outside_the_configured_projects(
    fixtures: Path, sites: tuple[FakeJira, ...]
) -> None:
    """A fixture set the pin does not cover is a misconfiguration, not a write."""
    with override_settings(JIRA_PROJECTS=["BEACON"]), pytest.raises(CommandError, match="ATLAS"):
        run_seed(fixtures, "--source", "jira")
    assert sites[0].writes == []


def test_history_is_performed_rather_than_declared() -> None:
    """Create, then comments, then one PUT per due-date change, then transitions.

    Jira refuses to backdate `created` or accept injected changelog rows, so the
    ordering here *is* the history the agent later reads.
    """
    site = FakeJira()
    company = load_company(COMPANY)
    issues = load_issues(ISSUES)
    seed_jira(jira_client(site), company, issues, progress=lambda line: None)

    first = issues[0]
    key = next(k for k, v in site.projects["ATLAS"].items() if v["summary"] == first.summary)
    writes = [(r.method, r.path) for r in site.writes]
    create = ("POST", "/rest/api/3/issue")
    start = writes.index(create)
    end = writes.index(create, start + 1)

    assert writes[start:end] == [
        create,
        ("POST", f"/rest/api/3/issue/{key}/comment"),
        ("POST", f"/rest/api/3/issue/{key}/comment"),
        ("PUT", f"/rest/api/3/issue/{key}"),
        ("PUT", f"/rest/api/3/issue/{key}"),
        ("POST", f"/rest/api/3/issue/{key}/transitions"),
    ]
    # The last PUT wins, which is the final due date the fixture records.
    assert site.projects["ATLAS"][key]["duedate"] == "2026-08-07"
    assert site.projects["ATLAS"][key]["status"] == "In Progress"

    due_dates = [r.body["fields"]["duedate"] for r in site.writes if r.method == "PUT"]
    assert due_dates == ["2026-07-10", "2026-08-07"]


def test_the_owner_is_recorded_as_a_label_and_named_in_the_description() -> None:
    """Jira labels cannot hold a space, so the owner becomes owner-first-last."""
    site = FakeJira()
    seed_jira(
        jira_client(site), load_company(COMPANY), load_issues(ISSUES), progress=lambda line: None
    )
    record = next(r for r in site.projects["ATLAS"].values() if "refunds API" in r["summary"])

    assert "owner-priya-raman" in record["labels"]
    assert all(" " not in label for label in record["labels"])
    rendered = json.dumps(record["description"])
    assert "Priya Raman" in rendered


def test_owner_labels_are_sanitized_and_deduplicated() -> None:
    fixture = IssueFixture(
        project="ATLAS", summary="x", owner="Priya Raman", labels=("Refunds", "refunds", " ")
    )
    assert owner_labels(fixture) == ["refunds", "owner-priya-raman"]


def test_comments_are_sent_as_a_document_and_attributed() -> None:
    """REST v3 refuses a plain string, and one account posts every comment."""
    site = FakeJira()
    seed_jira(
        jira_client(site), load_company(COMPANY), load_issues(ISSUES), progress=lambda line: None
    )
    comment = next(r for r in site.writes if r.path.endswith("/comment"))

    assert comment.body["body"]["type"] == "doc"
    assert "Priya Raman: Blocked on the provider" in json.dumps(comment.body)


@override_settings(**SEED_SETTINGS)
def test_gmail_label_is_created_only_when_absent(fixtures: Path) -> None:
    mailbox = load_mailbox(GMAIL)

    absent = FakeGmail()
    seed_gmail(
        gmail_client(absent),
        mailbox,
        query_scope="label:vantage-labs",
        progress=lambda line: None,
    )
    assert [r.path for r in absent.creates()].count("/gmail/v1/users/me/labels") == 1

    present = FakeGmail(labels=[{"id": "Label_3", "name": FIXTURE_LABEL}])
    seed_gmail(
        gmail_client(present),
        mailbox,
        query_scope="label:vantage-labs",
        progress=lambda line: None,
    )
    assert [r.path for r in present.creates()].count("/gmail/v1/users/me/labels") == 0
    assert all("Label_3" in message.label_ids for message in present.messages)


def test_gmail_messages_are_backdated_labelled_and_addressed_to_the_mailbox() -> None:
    """`{{me}}` is substituted, the date header is honoured, INBOX is applied."""
    site = FakeGmail()
    seed_gmail(gmail_client(site), load_mailbox(GMAIL), query_scope="", progress=lambda line: None)
    inserts = [r for r in site.requests if r.path.endswith("/messages") and r.method == "POST"]

    assert all("internalDateSource=dateHeader" in r.query for r in inserts)
    delay = next(m for m in site.messages if "slipped" in m.subject)
    assert delay.headers["To"] == MAILBOX
    assert MAILBOX in delay.headers["Cc"] or "marcus@" in delay.headers["Cc"]
    assert "08 Jun 2026" in delay.headers["Date"]
    assert LABEL_INBOX in delay.label_ids
    assert "{{me}}" not in json.dumps([r.body for r in inserts])


def test_gmail_refuses_fixtures_the_scoped_agent_could_never_see() -> None:
    """A label mismatch makes every fixture invisible to the agent's client."""
    with pytest.raises(SeedError, match="would never see them"):
        seed_gmail(
            gmail_client(FakeGmail()),
            load_mailbox(GMAIL),
            query_scope="label:some-other-label",
            progress=lambda line: None,
        )


def test_label_in_scope_reads_the_configured_pin() -> None:
    assert label_in_scope('label:"Vantage Labs"') == "Vantage Labs"
    assert label_in_scope("label:vantage-labs") == "vantage-labs"
    assert label_in_scope("from:someone@example.test") == ""


def test_an_undated_gmail_fixture_is_refused() -> None:
    broken = {**GMAIL, "messages": [{**GMAIL["messages"][0], "date": "last tuesday"}]}  # type: ignore[dict-item]
    with pytest.raises(SeedError, match="anchor a timeline"):
        load_mailbox(broken)


def test_build_rfc5322_needs_both_ends() -> None:
    fixture = MessageFixture(
        sender="",
        to="x@example.test",
        subject="s",
        sent_at=load_mailbox(GMAIL).messages[0].sent_at,
        body="b",
    )
    with pytest.raises(SeedError, match="From and To"):
        build_rfc5322(fixture)


def test_notion_pages_are_created_under_the_configured_parent() -> None:
    site = FakeNotion()
    pages = load_pages(NOTION)
    seed_notion(notion_client(site), PARENT_PAGE_ID, pages, progress=lambda line: None)

    created = site.creates()
    assert len(created) == 2
    assert {r.body["parent"]["page_id"] for r in created} == {
        "3c34fab1-2b9b-80d6-8cfb-c64d5b8cebe0"
    }

    site.reset()
    counts = seed_notion(notion_client(site), PARENT_PAGE_ID, pages, progress=lambda line: None)
    assert (counts.created, counts.skipped) == (0, 2)
    assert site.writes == []


def test_notion_requires_a_parent_page() -> None:
    with pytest.raises(SeedError, match="parent page id is required"):
        seed_notion(notion_client(FakeNotion()), "  ", load_pages(NOTION), progress=lambda x: None)


def test_markdown_becomes_the_supported_block_types() -> None:
    blocks = markdown_to_blocks(
        "# Title\n\n- a bullet\n2. second\n> quoted\n- [x] done\n---\n```sql\nSELECT 1\n```\n"
        "Plain **bold** and `code` and [link](https://example.test)."
    )
    assert [block["type"] for block in blocks] == [
        "heading_1",
        "bulleted_list_item",
        "numbered_list_item",
        "quote",
        "to_do",
        "divider",
        "code",
        "paragraph",
    ]
    assert blocks[4]["to_do"]["checked"] is True
    assert blocks[6]["code"]["language"] == "sql"
    spans = blocks[7]["paragraph"]["rich_text"]
    assert [span["text"]["content"] for span in spans if span.get("annotations")] == [
        "bold",
        "code",
    ]
    assert spans[-2]["text"]["link"] == {"url": "https://example.test"}


@override_settings(**SEED_SETTINGS)
def test_a_single_source_can_be_seeded_alone(
    fixtures: Path, sites: tuple[FakeJira, FakeNotion, FakeGmail]
) -> None:
    jira, notion, gmail = sites
    run_seed(fixtures, "--source", "notion")

    assert notion.creates()
    assert jira.requests == []
    assert gmail.requests == []


@override_settings(**{**SEED_SETTINGS, "DEMO_NOTION": False})
def test_an_unconfigured_source_is_skipped_but_never_silently(
    fixtures: Path, sites: tuple[FakeJira, FakeNotion, FakeGmail]
) -> None:
    assert "notion: not configured" in run_seed(fixtures)
    with pytest.raises(CommandError, match="notion is not configured"):
        run_seed(fixtures, "--source", "notion")


def test_the_committed_fixtures_still_parse() -> None:
    """The loaders are checked against the fixtures the demo actually seeds."""
    from django.conf import settings

    directory = Path(settings.BASE_DIR) / "seeder" / "fixtures"
    company = load_company(read_fixture(directory, "company.json"))
    issues = load_issues(read_fixture(directory, "issues.json"))
    pages = load_pages(read_fixture(directory, "notion.json"))
    mailbox = load_mailbox(read_fixture(directory, "gmail.json"))

    assert {project.key for project in company.projects} == {"ATLAS", "BEACON", "COMET"}
    assert {fixture.project for fixture in issues} <= {project.key for project in company.projects}
    assert all(fixture.summary for fixture in issues)
    assert pages and mailbox.messages
    # Every issue names its owner in prose, which is what the agent reads.
    assert all(not f.owner or f.owner in f.description for f in issues)


def test_the_committed_fixtures_declare_history_worth_replaying() -> None:
    from django.conf import settings

    issues = load_issues(
        read_fixture(Path(settings.BASE_DIR) / "seeder" / "fixtures", "issues.json")
    )
    with_history = [f for f in issues if f.due_date_changes or f.comments or f.transitions]

    assert with_history
    assert sum(f.mutations for f in issues) > len(issues)
