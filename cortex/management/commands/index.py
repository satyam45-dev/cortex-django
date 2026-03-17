"""`manage.py index` — drive the indexer from the command line.

The indexer's HTTP surface arrives with the Sources UI; until then this is how a
crawl is started, and it is also how the acceptance test proves the second run of
an unchanged corpus embeds nothing.
"""

from __future__ import annotations

from typing import Any

from django.core.management.base import BaseCommand, CommandError

from cortex.rag.factory import build_indexer
from cortex.rag.indexer import UnknownSourceError
from cortex.tasks.index import record_finished


class Command(BaseCommand):
    help = "Crawl a source into the vector store."

    def add_arguments(self, parser: Any) -> None:
        parser.add_argument(
            "--source",
            action="append",
            default=[],
            help="Source to index; repeatable. Omit to index every configured source.",
        )

    def handle(self, *args: Any, **options: Any) -> None:
        indexer = build_indexer()
        if indexer is None:
            raise CommandError("no sources are configured — see .env.example")

        requested: list[str] = list(options["source"]) or indexer.sources()
        for name in requested:
            try:
                stats = indexer.index_source(name)
            except UnknownSourceError as exc:
                raise CommandError(str(exc)) from exc

            record_finished(name)
            if stats.changed == 0:
                self.stdout.write(f"rag: index is up to date ({name}, {stats.fetched} documents)")
                continue
            self.stdout.write(
                f"rag: indexed {name} — fetched {stats.fetched}, changed {stats.changed}, "
                f"unchanged {stats.unchanged}, chunks {stats.chunks}, "
                f"embedded {stats.embedded}"
            )
