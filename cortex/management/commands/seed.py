"""`manage.py seed` — load the committed demo fixtures into Jira, Notion and Gmail.

Every write here is irreversible and lands in a live third-party account, which
is why `--confirm` is mandatory and why the fixture project keys are checked
against the configured pin before anything is sent.
"""

from __future__ import annotations

import logging
from argparse import ArgumentParser
from collections.abc import Callable
from pathlib import Path
from typing import Any

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError

from cortex.seeding import Progress, SeedError, read_fixture
from cortex.seeding.gmail import load_mailbox, seed_gmail
from cortex.seeding.jira import BULK_MAX_RETRY_DELAY, load_company, load_issues, seed_jira
from cortex.seeding.notion import load_pages, seed_notion
from cortex.tools.gmail import GmailClient, TokenSource, load_credentials, load_token
from cortex.tools.jira import JiraClient
from cortex.tools.notion import NotionClient

logger = logging.getLogger(__name__)

SOURCES = ("jira", "notion", "gmail")
CONFIRM_REQUIRED = (
    "seeding writes to live Jira, Notion and Gmail accounts and there is no undo; "
    "re-run with --confirm"
)


def fixtures_dir() -> Path:
    return Path(settings.BASE_DIR) / "seeder" / "fixtures"


def build_jira_client() -> JiraClient:
    """The seeder's Jira client, with the bulk retry ceiling."""
    return JiraClient(
        base_url=str(settings.JIRA_BASE_URL),
        email=str(settings.JIRA_EMAIL),
        api_token=str(settings.JIRA_API_TOKEN),
        max_retry_delay=BULK_MAX_RETRY_DELAY,
    )


def build_notion_client() -> NotionClient:
    return NotionClient(token=str(settings.NOTION_TOKEN), max_retry_delay=BULK_MAX_RETRY_DELAY)


def build_gmail_client() -> GmailClient:
    """Unscoped deliberately: the duplicate check has to see the whole mailbox,
    and every query it makes is a committed constant no model chose."""
    token_path = str(settings.GMAIL_TOKEN_PATH)
    source = TokenSource(
        credentials=load_credentials(str(settings.GMAIL_CREDENTIALS_JSON)),
        token=load_token(token_path, str(settings.GMAIL_TOKEN_JSON)),
        token_path=token_path,
    )
    return GmailClient(
        token_source=source, allow_unscoped=True, max_retry_delay=BULK_MAX_RETRY_DELAY
    )


class Command(BaseCommand):
    help = "Load the committed demo fixtures into Jira, Notion and Gmail. Idempotent."

    def add_arguments(self, parser: ArgumentParser) -> None:
        parser.add_argument(
            "--confirm",
            action="store_true",
            help="actually write; without it the command refuses to run",
        )
        parser.add_argument(
            "--source",
            choices=[*SOURCES, "all"],
            default="all",
            help="which source to seed (default: all)",
        )
        parser.add_argument("--fixtures", default="", help="directory holding the fixture files")

    def handle(self, *args: Any, **options: Any) -> None:
        if not options["confirm"]:
            raise CommandError(CONFIRM_REQUIRED)

        source = str(options["source"])
        given = str(options["fixtures"])
        directory = Path(given) if given else fixtures_dir()
        targets = SOURCES if source == "all" else (source,)

        # Gmail's credentials are the one input configuration cannot supply, and
        # the order is jira → notion → gmail: discovering them missing last
        # would mean hundreds of irreversible Jira writes and then a hard stop.
        if "gmail" in targets and settings.DEMO_GMAIL:
            self._check(build_gmail_client)

        explicit = source != "all"
        try:
            for target in targets:
                if target == "jira":
                    self._seed_jira(directory, explicit=explicit)
                elif target == "notion":
                    self._seed_notion(directory, explicit=explicit)
                else:
                    self._seed_gmail(directory, explicit=explicit)
        except SeedError as exc:
            raise CommandError(str(exc)) from exc

    @property
    def _progress(self) -> Progress:
        return self.stdout.write

    def _check(self, build: Callable[[], object]) -> None:
        """Fail on unusable credentials before anything has been written."""
        try:
            build()
        except (OSError, ValueError) as exc:
            raise CommandError(f"gmail credentials are not usable: {exc}") from exc

    def _seed_jira(self, directory: Path, *, explicit: bool) -> None:
        if not settings.DEMO_JIRA:
            self._absent("jira", explicit)
            return
        company = load_company(read_fixture(directory, "company.json"))
        issues = load_issues(read_fixture(directory, "issues.json"))

        # The site carries projects that are not ours, so the fixture keys are
        # checked against the pin before a single request goes out.
        fixture_keys = {project.key for project in company.projects}
        pinned = {str(key).strip().upper() for key in settings.JIRA_PROJECTS if str(key).strip()}
        stray = sorted(fixture_keys - pinned)
        if pinned and stray:
            raise CommandError(
                f"the fixtures cover {', '.join(sorted(fixture_keys))} but the configured "
                f"projects are {', '.join(sorted(pinned))}; refusing to write to {', '.join(stray)}"
            )

        result = seed_jira(build_jira_client(), company, issues, progress=self._progress)
        if result.failed:
            raise CommandError(
                f"{result.failed} issue(s) failed to seed; issues that were never created are "
                "retried on a re-run, but any reported as incomplete must be deleted first"
            )

    def _seed_notion(self, directory: Path, *, explicit: bool) -> None:
        if not settings.DEMO_NOTION:
            self._absent("notion", explicit)
            return
        pages = load_pages(read_fixture(directory, "notion.json"))
        seed_notion(
            build_notion_client(),
            str(settings.NOTION_PARENT_PAGE_ID),
            pages,
            progress=self._progress,
        )

    def _seed_gmail(self, directory: Path, *, explicit: bool) -> None:
        if not settings.DEMO_GMAIL:
            self._absent("gmail", explicit)
            return
        mailbox = load_mailbox(read_fixture(directory, "gmail.json"))
        seed_gmail(
            build_gmail_client(),
            mailbox,
            query_scope=str(settings.GMAIL_QUERY_SCOPE),
            progress=self._progress,
        )

    def _absent(self, source: str, explicit: bool) -> None:
        """An unconfigured source is skipped unless it was the one asked for."""
        if explicit:
            raise CommandError(f"{source} is not configured; set its credentials first")
        self.stdout.write(f"{source}: not configured, skipping")
