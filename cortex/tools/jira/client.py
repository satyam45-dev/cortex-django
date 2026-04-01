"""A thin Jira Cloud REST v3 client.

Thin is the design: no object model over Jira's, no cache. Retries, throttling
and response caps live in the shared transport; what stays here is what is
genuinely Jira's — basic auth, its three error-body shapes, the browse URL that
citations link to, and the narrow field sets each tool asks for.
"""

from __future__ import annotations

import base64
import json
import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from urllib.parse import quote

import httpx

from cortex.tools.base import InvalidArgumentError
from cortex.tools.transport import Client, permanent_status, redact_urls

logger = logging.getLogger(__name__)

# Labels evidence produced by this package.
SOURCE_JIRA = "jira"

# Exactly the fields the search lines render. Asking for everything still pays
# the transfer cost and invites a future edit to leak it all into the prompt.
SEARCH_FIELDS = "key,summary,status,assignee,duedate,updated"
# The search fields plus the ones only worth fetching for a single issue.
ISSUE_FIELD_SET = (
    "key,summary,description,status,assignee,reporter,priority,issuetype,"
    "resolution,project,parent,duedate,created,updated,labels"
)

DEFAULT_SEARCH_RESULTS = 25
# The ceiling is prompt budget, not what Jira will serve: 50 compact lines is
# already ~1.5k tokens carried on every later iteration of the loop.
MAX_SEARCH_RESULTS = 50
SEARCH_PAGE_SIZE = 50
# Long threads are real, but the most recent comments carry the current state.
MAX_COMMENTS_FETCHED = 50
MAX_CHANGELOG_FETCHED = 100
# So an unfamiliar site cannot spend the prompt budget on a project directory.
MAX_PROJECTS_LISTED = 50
# Ceiling on one indexing crawl of a site.
INDEX_MAX_ISSUES = 400

# What the write tools do, no more — nothing here grants deletion.
WRITE_PERMISSIONS = ("CREATE_ISSUES", "EDIT_ISSUES", "ADD_COMMENTS", "TRANSITION_ISSUES")

# Keys are interpolated into request paths, so they are validated rather than
# merely escaped, and the model gets a precise correction when it invents one.
ISSUE_KEY_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9]*-[1-9][0-9]*$")

# Jira emits a numeric zone offset without a colon; these back up fromisoformat.
_TIME_LAYOUTS = ("%Y-%m-%dT%H:%M:%S.%f%z", "%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%d")


class JiraAPIError(Exception):
    """A non-2xx response from Jira.

    Jira's own strings are surfaced — a malformed JQL comes back as a precise
    explanation the model can act on — but the request URL never is, so an error
    cannot carry credentials into the stored transcript.
    """

    def __init__(self, status_code: int, messages: list[str] | None = None) -> None:
        self.status_code = status_code
        self.messages: list[str] = list(messages or [])
        rendered = f"jira: HTTP {status_code}"
        if self.messages:
            # Redacted because Jira's message can echo the request back, and
            # this text is persisted and shown.
            rendered = f"{rendered}: {redact_urls('; '.join(self.messages))}"
        super().__init__(rendered)

    def not_found(self) -> bool:
        """Tells "this does not exist yet" from a real failure."""
        return self.status_code == 404

    def permanent(self) -> bool:
        """Whether the loop should bother with a second attempt."""
        return permanent_status(self.status_code)


def parse_error(status: int, raw: bytes) -> Exception:
    """Extract Jira's error strings, which arrive in three shapes by endpoint."""
    body_text = raw.decode("utf-8", "replace").strip()
    if not body_text:
        return JiraAPIError(status)
    try:
        body = json.loads(body_text)
    except ValueError:
        # Not JSON at all (an HTML error page): the status is the only
        # trustworthy signal and the body is not worth surfacing.
        return JiraAPIError(status)
    if not isinstance(body, dict):
        return JiraAPIError(status)

    messages = [item for item in body.get("errorMessages") or [] if isinstance(item, str) and item]
    single = body.get("errorMessage")
    if isinstance(single, str) and single:
        messages.append(single)
    errors = body.get("errors")
    if isinstance(errors, dict):
        # Sorted: this text becomes a tool observation AND is persisted, so key
        # order would make two otherwise identical runs differ.
        messages.extend(f"{field}: {errors[field]}" for field in sorted(errors))
    return JiraAPIError(status, messages)


@dataclass(frozen=True)
class Account:
    """The account an API token authenticates as. `email` may be empty —
    Atlassian privacy settings can hide it even on /myself."""

    account_id: str
    display_name: str = ""
    email: str = ""


class JiraClient:
    """Talks to one Jira Cloud site over REST v3."""

    def __init__(
        self,
        *,
        base_url: str,
        email: str,
        api_token: str,
        http_client: httpx.Client | None = None,
        max_retries: int = 0,
        min_interval: float = 0.0,
        max_retry_delay: float = 0.0,
    ) -> None:
        base = base_url.strip().rstrip("/")
        if not base:
            raise ValueError("jira: base_url is required")
        if not email.strip():
            raise ValueError("jira: email is required")
        if not api_token.strip():
            raise ValueError("jira: api_token is required")
        self.base_url = base

        credential = base64.b64encode(f"{email}:{api_token}".encode()).decode("ascii")

        def authorize(request: httpx.Request) -> None:
            request.headers["Authorization"] = f"Basic {credential}"

        self._http = Client(
            name=SOURCE_JIRA,
            base_url=base,
            http_client=http_client,
            max_retries=max_retries,
            min_interval=min_interval,
            max_retry_delay=max_retry_delay,
            authorize=authorize,
            parse_error=parse_error,
        )

    @property
    def transport(self) -> Client:
        """The shared transport, for the operator-run seeder.

        This client is read-only by design, so a writer drives the transport
        directly rather than gaining a mutating method a model could reach.
        """
        return self._http

    def browse_url(self, key: str) -> str:
        """The human-facing URL a citation clicks through to."""
        return f"{self.base_url}/browse/{quote(key, safe='')}"

    def get(self, path: str, params: Mapping[str, Any] | None = None) -> Any:
        return self._http.get(path, params)

    def myself(self) -> Account:
        """The account this API token authenticates as.

        It doubles as the live credential check for the paste-a-connection flow:
        a bad token surfaces here as a `JiraAPIError` before anything is stored.
        """
        body = self.get("/rest/api/3/myself")
        account_id = field_text(body, "accountId")
        if not account_id:
            # Not an API error: something answered, but it was not a Jira site.
            raise ValueError("jira: /myself returned no accountId")
        return Account(
            account_id=account_id,
            display_name=field_text(body, "displayName"),
            email=field_text(body, "emailAddress"),
        )

    def list_projects(self) -> list[dict[str, Any]]:
        """/project/search rather than the deprecated /project, whose unbounded
        array would put a whole project directory in the prompt."""
        payload = self.get(
            "/rest/api/3/project/search",
            {"maxResults": MAX_PROJECTS_LISTED, "orderBy": "key"},
        )
        return list_of_dicts(payload, "values")

    def search_issues(self, jql: str, limit: int) -> list[dict[str, Any]]:
        """Run a JQL search, following the cursor until limit is reached.

        /search/jql replaced the removed /search; it is cursor-paginated and
        reports no total, so termination is on an absent token, never a count.
        """
        collected: list[dict[str, Any]] = []
        page_token = ""
        pages = 0

        while len(collected) < limit:
            params: dict[str, Any] = {
                "jql": jql,
                "fields": SEARCH_FIELDS,
                "maxResults": min(limit - len(collected), SEARCH_PAGE_SIZE),
            }
            if page_token:
                params["nextPageToken"] = page_token

            payload = self.get("/rest/api/3/search/jql", params)
            pages += 1
            issues = list_of_dicts(payload, "issues")
            collected.extend(issues)

            next_token = field_text(payload, "nextPageToken")
            is_last = bool(payload.get("isLast")) if isinstance(payload, dict) else True
            # An absent cursor is the authoritative end-of-results signal;
            # isLast is advisory and not sent by every deployment.
            if not next_token or is_last or not issues:
                break
            page_token = next_token

        logger.debug("jira search paged", extra={"pages": pages, "issues": len(collected)})
        return collected[:limit]

    def get_issue(self, key: str) -> dict[str, Any]:
        payload = self.get(f"/rest/api/3/issue/{quote(key, safe='')}", {"fields": ISSUE_FIELD_SET})
        return payload if isinstance(payload, dict) else {}

    def get_changelog(self, key: str) -> tuple[list[dict[str, Any]], int]:
        """The changelog page plus the thread's true length."""
        payload = self.get(
            f"/rest/api/3/issue/{quote(key, safe='')}/changelog",
            {"maxResults": MAX_CHANGELOG_FETCHED},
        )
        return list_of_dicts(payload, "values"), field_int(payload, "total")

    def fetch_comments(self, key: str) -> tuple[list[dict[str, Any]], int]:
        """One issue's comment thread, oldest first, plus its true length.

        The total is returned rather than inferred from a full page: a thread of
        exactly 50 must not be reported as truncated, and "50 of 214" is a fact
        the model acts on.
        """
        payload = self.get(
            f"/rest/api/3/issue/{quote(key, safe='')}/comment",
            {"maxResults": MAX_COMMENTS_FETCHED, "orderBy": "created"},
        )
        return list_of_dicts(payload, "comments"), field_int(payload, "total")

    def my_permissions(self, project_key: str, keys: list[str]) -> dict[str, bool]:
        """Which of the requested permission keys this token's account holds.

        project_key is optional: without it Jira answers "could you do this
        somewhere?" rather than "can you do this here?".
        """
        if not keys:
            return {}
        # Required since 2020: an omitted permissions list is a 400, which would
        # fail the check for a reason unrelated to the account's rights.
        params: dict[str, Any] = {"permissions": ",".join(keys)}
        if project_key.strip():
            params["projectKey"] = project_key.strip().upper()

        payload = self.get("/rest/api/3/mypermissions", params)
        granted = payload.get("permissions") if isinstance(payload, dict) else None
        held = granted if isinstance(granted, dict) else {}
        return {key: bool(sub_object(held, key).get("havePermission")) for key in keys}

    def missing_write_permissions(self, project_key: str = "") -> list[str]:
        """The write permissions the account lacks, sorted."""
        held = self.my_permissions(project_key, list(WRITE_PERMISSIONS))
        return sorted(key for key, have in held.items() if not have)


def normalize_issue_key(key: str) -> str:
    """Validate and upper-case an issue key."""
    trimmed = key.strip().upper()
    if not ISSUE_KEY_PATTERN.match(trimmed):
        # Invalid arguments skip the retry: it will be just as invalid next time.
        raise InvalidArgumentError(
            f"{key!r} is not a valid Jira issue key; expected a form like ATLAS-145"
        )
    return trimmed


def parse_jira_time(value: str) -> datetime | None:
    """Parse a Jira timestamp, or None when absent or unparseable.

    None rather than the zero time: a missing citation timestamp should read as
    unknown rather than as the year 1.
    """
    trimmed = value.strip()
    if not trimmed:
        return None
    try:
        return datetime.fromisoformat(trimmed)
    except ValueError:
        pass
    for layout in _TIME_LAYOUTS:
        try:
            return datetime.strptime(trimmed, layout)
        except ValueError:
            continue
    return None


def format_date(value: str) -> str:
    """Render a timestamp as the bare date the agent reasons over. An
    unparseable value falls back to the raw string rather than being dropped."""
    if not value.strip():
        return "none"
    parsed = parse_jira_time(value)
    return parsed.strftime("%Y-%m-%d") if parsed else value


def sub_object(node: Any, key: str) -> dict[str, Any]:
    """A possibly-absent sub-object, as a dict."""
    value = node.get(key) if isinstance(node, dict) else None
    return value if isinstance(value, dict) else {}


def field_text(node: Any, key: str, fallback: str = "") -> str:
    """A possibly-absent string field."""
    value = node.get(key) if isinstance(node, dict) else None
    return value if isinstance(value, str) and value else fallback


def field_int(node: Any, key: str) -> int:
    value = node.get(key) if isinstance(node, dict) else None
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def named(node: Any, key: str, fallback: str) -> str:
    """The display name of a status, priority, type or resolution sub-object."""
    return field_text(sub_object(node, key), "name", fallback)


def display(node: Any, key: str, fallback: str) -> str:
    """The display name of a user sub-object."""
    return field_text(sub_object(node, key), "displayName", fallback)


def list_of_dicts(node: Any, key: str) -> list[dict[str, Any]]:
    """A possibly-absent array field, with non-object entries dropped."""
    value = node.get(key) if isinstance(node, dict) else None
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, dict)]
