"""The Jira half of the seeder: projects, issues, and the history replayed onto them.

Jira will not backdate `created` and will not accept injected changelog rows, so
a fixture that merely states "the due date moved" produces an empty changelog.
The history is therefore performed — one real mutation per recorded change.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import quote

from cortex.seeding import Counts, Progress, SeedError, as_mapping, mappings, text, text_list
from cortex.tools.jira import JiraAPIError, JiraClient, text_to_adf
from cortex.tools.transport import Client

logger = logging.getLogger(__name__)

PROJECT_KEY_PATTERN = re.compile(r"^[A-Z][A-Z0-9]{1,9}$")
ISSUE_KEY_PATTERN = re.compile(r"^([A-Z][A-Z0-9]*)-[1-9][0-9]*$")

# A free site offers a team-managed kanban board; the basic template is the
# fallback for a site that rejects it.
KANBAN_TEMPLATE = "com.pyxis.greenhopper.jira:gh-simplified-agility-kanban"
BASIC_TEMPLATE = "com.pyxis.greenhopper.jira:gh-simplified-basic"

SUMMARY_PAGE_SIZE = 50
# A runaway backstop rather than a real limit: three projects of ~100 issues is
# two pages each.
MAX_SUMMARY_PAGES = 200

# Jira answers a throttled bulk write with a Retry-After of 30-60s. The agent
# path's 8s clamp would burn the whole retry budget inside that window.
BULK_MAX_RETRY_DELAY = 90.0
DEFAULT_ISSUE_TYPE = "Task"


@dataclass(frozen=True)
class ProjectFixture:
    key: str
    name: str
    description: str = ""
    lead: str = ""


@dataclass(frozen=True)
class Company:
    name: str
    description: str
    projects: tuple[ProjectFixture, ...]


@dataclass(frozen=True)
class CommentFixture:
    author: str
    body: str


@dataclass(frozen=True)
class IssueFixture:
    """One issue to seed, with the history to replay onto it."""

    project: str
    summary: str
    description: str = ""
    issue_type: str = DEFAULT_ISSUE_TYPE
    owner: str = ""
    priority: str = ""
    labels: tuple[str, ...] = ()
    due_date: str = ""
    due_date_changes: tuple[str, ...] = ()
    transitions: tuple[str, ...] = ()
    comments: tuple[CommentFixture, ...] = ()

    @property
    def mutations(self) -> int:
        """API calls this fixture costs: a create, the comments, one PUT per due
        date, and a read plus a post per transition."""
        return 1 + len(self.comments) + len(self.due_date_changes) + 2 * len(self.transitions)


def load_company(raw: Any) -> Company:
    """Parse company.json."""
    body = as_mapping(raw)
    projects = tuple(
        ProjectFixture(
            key=text(item, "key").upper(),
            name=text(item, "name"),
            description=text(item, "description"),
            lead=text(item, "lead"),
        )
        for item in mappings(body.get("projects"))
    )
    if not projects:
        raise SeedError("company.json lists no projects")
    for project in projects:
        if not PROJECT_KEY_PATTERN.match(project.key):
            raise SeedError(f"company.json has an invalid project key {project.key!r}")
    return Company(
        name=text(body, "company"), description=text(body, "description"), projects=projects
    )


def load_issues(raw: Any) -> tuple[IssueFixture, ...]:
    """Parse issues.json."""
    fixtures: list[IssueFixture] = []
    for item in mappings(raw):
        summary = text(item, "summary")
        if not summary:
            raise SeedError("issues.json holds an issue with no summary")
        fixtures.append(
            IssueFixture(
                project=text(item, "project").upper(),
                summary=summary,
                description=text(item, "description"),
                issue_type=text(item, "type") or DEFAULT_ISSUE_TYPE,
                owner=text(item, "owner"),
                priority=text(item, "priority"),
                labels=tuple(text_list(item, "labels")),
                due_date=text(item, "due_date"),
                due_date_changes=tuple(text_list(item, "due_date_changes")),
                transitions=tuple(text_list(item, "transitions")),
                comments=tuple(
                    CommentFixture(author=text(c, "author"), body=text(c, "body"))
                    for c in mappings(item.get("comments"))
                ),
            )
        )
    if not fixtures:
        raise SeedError("issues.json holds no issues")
    return tuple(fixtures)


def owner_labels(fixture: IssueFixture) -> list[str]:
    """The fixture's labels plus the intended owner.

    The free site has exactly one real account, so `assignee` cannot carry the
    owner; a label makes it filterable and the description names them in prose.
    """
    labels = list(fixture.labels)
    if fixture.owner:
        labels.append(f"owner-{fixture.owner}")
    return sanitize_labels(labels)


def sanitize_labels(labels: Iterable[str]) -> list[str]:
    """Jira rejects whitespace in a label, so spaces become hyphens rather than
    being dropped: "Priya Raman" stays legible as "priya-raman"."""
    out: list[str] = []
    seen: set[str] = set()
    for label in labels:
        cleaned = "-".join(label.lower().split()).strip("-")
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            out.append(cleaned)
    return out


class JiraWriter:
    """The write half of the Jira API, and the guard that confines it.

    `JiraClient` is read-only by design — nothing a model can invoke mutates
    Jira — so the seeder drives its transport, which keeps the throttle, the
    `Retry-After` backoff and the error parsing the bulk run depends on.
    """

    def __init__(self, client: JiraClient, allowed_projects: Iterable[str]) -> None:
        self._http: Client = client.transport
        self._allowed = {key.strip().upper() for key in allowed_projects}
        if not self._allowed:
            raise SeedError("the seeder was given no project keys to write to")

    def guard(self, project_key: str) -> str:
        """Refuse any write outside the fixture set.

        The demo site carries projects that are not ours, and a stray key here
        would be an irreversible write to somebody else's board.
        """
        key = project_key.strip().upper()
        if key not in self._allowed:
            raise SeedError(
                f"refusing to write to project {key!r}: the fixtures cover "
                f"{', '.join(sorted(self._allowed))}"
            )
        return key

    def _guard_issue(self, issue_key: str) -> str:
        key = issue_key.strip().upper()
        match = ISSUE_KEY_PATTERN.match(key)
        if not match:
            raise SeedError(f"{issue_key!r} is not a valid Jira issue key")
        self.guard(match.group(1))
        return key

    def current_account(self) -> tuple[str, str]:
        """The account the API token authenticates as: its id and display name."""
        body = as_mapping(self._http.get("/rest/api/3/myself"))
        account_id = text(body, "accountId")
        if not account_id:
            raise SeedError("jira: /myself returned no accountId")
        return account_id, text(body, "displayName")

    def get_project(self, key: str) -> Mapping[str, Any] | None:
        """None when the project does not exist, so "create it" stays
        distinguishable from "something broke"."""
        guarded = self.guard(key)
        try:
            return as_mapping(self._http.get(f"/rest/api/3/project/{quote(guarded, safe='')}"))
        except JiraAPIError as exc:
            if exc.not_found():
                return None
            raise

    def create_project(self, project: ProjectFixture, lead_account_id: str) -> str:
        """Create a team-managed software project, falling back to the basic
        template for a site that does not offer the kanban one."""
        key = self.guard(project.key)

        def attempt(template: str) -> Mapping[str, Any]:
            body: dict[str, Any] = {
                "key": key,
                "name": project.name,
                "projectTypeKey": "software",
                "projectTemplateKey": template,
                "assigneeType": "PROJECT_LEAD",
            }
            if project.description:
                body["description"] = project.description
            if lead_account_id:
                body["leadAccountId"] = lead_account_id
            return as_mapping(self._http.post("/rest/api/3/project", body))

        try:
            created = attempt(KANBAN_TEMPLATE)
        except JiraAPIError as exc:
            if exc.status_code != 400:
                raise
            logger.warning(
                "kanban template rejected, retrying with the basic template",
                extra={"project": key},
            )
            created = attempt(BASIC_TEMPLATE)
        return text(created, "key") or key

    def list_issue_summaries(self, project_key: str) -> dict[str, str]:
        """Map every existing summary in a project to its issue key.

        One paged search rather than a lookup per issue: JQL `summary ~ "..."`
        is a fuzzy text match, so per-issue checks would be both wrong and ~100
        extra requests.
        """
        key = self.guard(project_key)
        by_summary: dict[str, str] = {}
        page_token = ""

        for _ in range(MAX_SUMMARY_PAGES):
            params: dict[str, Any] = {
                "jql": f"project = {key} ORDER BY created ASC",
                "fields": "summary",
                "maxResults": SUMMARY_PAGE_SIZE,
            }
            if page_token:
                params["nextPageToken"] = page_token
            page = as_mapping(self._http.get("/rest/api/3/search/jql", params))

            issues = mappings(page.get("issues"))
            for issue in issues:
                summary = text(as_mapping(issue.get("fields")), "summary")
                # First writer wins: an interrupted run's duplicate is left
                # alone rather than compounded.
                if summary and summary not in by_summary:
                    by_summary[summary] = text(issue, "key")

            next_token = text(page, "nextPageToken")
            if not next_token or bool(page.get("isLast")) or not issues:
                break
            if next_token == page_token:
                raise SeedError(f"listing existing issues in {key}: the cursor did not advance")
            page_token = next_token

        return by_summary

    def create_issue(self, fixture: IssueFixture) -> str:
        """Create one issue and return its key.

        Optional fields are shed in stages if Jira rejects them, because which
        fields a project exposes depends on its template and screen config.
        """
        key = self.guard(fixture.project)

        def build(stage: int) -> dict[str, Any]:
            fields: dict[str, Any] = {
                "project": {"key": key},
                "summary": fixture.summary,
                "issuetype": {"name": fixture.issue_type or DEFAULT_ISSUE_TYPE},
            }
            if fixture.description:
                fields["description"] = text_to_adf(fixture.description)
            if stage < 1 and fixture.priority:
                fields["priority"] = {"name": fixture.priority}
            if stage < 2:
                labels = owner_labels(fixture)
                if labels:
                    fields["labels"] = labels
                if fixture.due_date:
                    fields["duedate"] = fixture.due_date
            return {"fields": fields}

        # Priority is decorative; the owner label and the due date are the only
        # structured record of the intended assignee and the original deadline,
        # so they are shed last and loudly.
        first_error: JiraAPIError | None = None
        for stage in range(3):
            if stage == 1:
                logger.warning(
                    "issue rejected, retrying without priority",
                    extra={"project": key, "summary": fixture.summary},
                )
            elif stage == 2:
                logger.error(
                    "issue rejected again, retrying without labels and due date — the intended "
                    "owner and the original deadline will NOT be recorded on this issue",
                    extra={"project": key, "summary": fixture.summary},
                )
            try:
                return self._post_issue(build(stage))
            except JiraAPIError as exc:
                if exc.status_code != 400:
                    raise
                first_error = first_error or exc
        raise first_error if first_error else SeedError(f"jira: could not create an issue in {key}")

    def _post_issue(self, body: Mapping[str, Any]) -> str:
        created = as_mapping(self._http.post("/rest/api/3/issue", body))
        key = text(created, "key")
        if not key:
            raise SeedError("jira: the created issue came back without a key")
        return key

    def add_comment(self, issue_key: str, body: str) -> None:
        """REST v3 takes the document format, never a plain string."""
        key = self._guard_issue(issue_key)
        path = f"/rest/api/3/issue/{quote(key, safe='')}/comment"
        self._http.post(path, {"body": text_to_adf(body)}, decode=False)

    def set_due_date(self, issue_key: str, due_date: str) -> None:
        """Called once per recorded change rather than once with the final
        value: each call is the changelog row the agent later discovers."""
        key = self._guard_issue(issue_key)
        path = f"/rest/api/3/issue/{quote(key, safe='')}"
        self._http.put(path, {"fields": {"duedate": due_date}}, decode=False)

    def transition_to_status(self, issue_key: str, status_name: str) -> None:
        """Move an issue to the named status.

        Transition ids are per-project and depend on the current status, so the
        available ones are re-read before each move.
        """
        key = self._guard_issue(issue_key)
        path = f"/rest/api/3/issue/{quote(key, safe='')}/transitions"
        available = mappings(as_mapping(self._http.get(path)).get("transitions"))

        target = status_name.strip().lower()

        def matches(candidate: str) -> bool:
            return candidate.strip().lower() == target

        # On the destination status first: boards name a transition after the
        # action ("Start progress") while a fixture names the state.
        chosen = next(
            (t for t in available if matches(text(as_mapping(t.get("to")), "name"))),
            None,
        ) or next((t for t in available if matches(text(t, "name"))), None)
        if chosen is None:
            offered = ", ".join(
                f"{text(t, 'name')}->{text(as_mapping(t.get('to')), 'name')}" for t in available
            )
            raise SeedError(
                f"no transition on {key} leads to status {status_name!r} (available: {offered})"
            )
        self._http.post(path, {"transition": {"id": text(chosen, "id")}}, decode=False)


@dataclass
class JiraResult(Counts):
    """The seed's tally, plus the issues left with incomplete history."""

    partial: list[str] = field(default_factory=list)


def seed_jira(
    client: JiraClient,
    company: Company,
    issues: Sequence[IssueFixture],
    *,
    progress: Progress,
) -> JiraResult:
    """Create the fixture projects and issues, replaying each issue's history."""
    allowed = {project.key for project in company.projects}
    stray = sorted({fixture.project for fixture in issues} - allowed)
    if stray:
        raise SeedError(f"issues.json names projects absent from company.json: {', '.join(stray)}")

    writer = JiraWriter(client, allowed)
    account_id, display_name = writer.current_account()
    progress(f"jira: authenticated as {display_name}")

    for project in company.projects:
        if writer.get_project(project.key) is not None:
            progress(f"jira: project {project.key} already exists")
            continue
        created = writer.create_project(project, account_id)
        progress(f"jira: project {created} created")

    existing: dict[str, str] = {}
    for project in company.projects:
        summaries = writer.list_issue_summaries(project.key)
        existing.update(summaries)
        progress(f"jira: {len(summaries)} existing issue(s) in {project.key}")

    result = JiraResult()
    for fixture in issues:
        if fixture.summary in existing:
            result.skipped += 1
            continue
        try:
            key = _seed_issue(writer, fixture, result)
        except (JiraAPIError, SeedError) as exc:
            result.failed += 1
            # A partial failure is NOT self-healing: the next run's existence
            # check skips the issue, so the key has to be named to be repaired.
            logger.error(
                "failed to seed issue",
                extra={"project": fixture.project, "summary": fixture.summary, "error": str(exc)},
            )
            progress(f"jira: FAILED {fixture.summary}: {exc}")
            continue
        existing[fixture.summary] = key
        result.created += 1
        if result.created % 10 == 0:
            progress(f"jira: {result.created} issue(s) created")

    progress(f"jira: {result}")
    if result.partial:
        progress(
            "jira: these issues exist with INCOMPLETE history and will be skipped on a re-run; "
            f"delete them in Jira, then re-run: {', '.join(result.partial)}"
        )
    return result


def _seed_issue(writer: JiraWriter, fixture: IssueFixture, result: JiraResult) -> str:
    """Create one issue and replay its history onto it, in order."""
    key = writer.create_issue(fixture)
    try:
        # Comments first, so the discussion reads as the reason the dates moved
        # rather than as an afterthought.
        for comment in fixture.comments:
            # Every comment is posted by the one account the token owns, so the
            # intended author is named in the body — what the agent reads.
            writer.add_comment(key, f"{comment.author}: {comment.body}")
        for due_date in fixture.due_date_changes:
            writer.set_due_date(key, due_date)
        for status in fixture.transitions:
            writer.transition_to_status(key, status)
    except (JiraAPIError, SeedError):
        result.partial.append(key)
        raise
    return key
