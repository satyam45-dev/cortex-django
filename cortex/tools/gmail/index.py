"""The Gmail indexing crawl.

Ports `internal/tools/gmail/index.go`. It lives here so it can reuse
`index_query`, `get_message` and `extract_body`. The scope reuse is the part that
matters: `GMAIL_QUERY_SCOPE` is what confines Cortex to the seeded fixtures, and
an indexer that ignored it would quietly copy the operator's personal mail into
the vector store — permanently, and where a citation could surface it.
"""

from __future__ import annotations

import logging

from cortex.tools.base import Document
from cortex.tools.gmail.client import INDEX_MAX_MESSAGES, GmailClient, web_url
from cortex.tools.gmail.mime import extract_body, format_date
from cortex.tools.gmail.tools import SOURCE_GMAIL

logger = logging.getLogger(__name__)


class GmailSource:
    """Adapts a `GmailClient` to the indexing pipeline."""

    def __init__(self, client: GmailClient, limit: int = 0) -> None:
        self._client = client
        self._limit = limit if limit > 0 else INDEX_MAX_MESSAGES

    def name(self) -> str:
        return SOURCE_GMAIL

    def fetch_all(self) -> list[Document]:
        """Crawl the mailbox within the configured scope.

        Two round trips per message is Gmail's shape: the list endpoint returns
        bare ids and the body only comes from a full fetch. A message that fails
        to fetch is skipped — anything else would let one id deleted between the
        list call and the fetch call cost the entire crawl.
        """
        documents: list[Document] = []
        for message_id in self._client.list_message_ids(self._limit):
            try:
                message = self._client.get_message(message_id, "full")
            except Exception as exc:
                logger.warning(
                    "gmail: skipping a message that could not be read for indexing",
                    extra={"message_id": message_id, "error": str(exc)},
                )
                continue

            body, from_html = extract_body(message.payload)
            if not body.strip():
                # Attachment-only and calendar messages are real and common, and
                # a document whose only content is its headers retrieves noise
                # for every query.
                continue

            lines = [f"# {message.subject()}\n", f"From: {message.header('From')}"]
            recipient = message.header("To")
            if recipient:
                lines.append(f"To: {recipient}")
            lines.append(f"Date: {format_date(message.sent_at())}\n")
            lines.append(body)

            metadata: dict[str, object] = {
                "from": message.header("From"),
                "to": recipient,
                "thread_id": message.thread_id,
                "labels": list(message.label_ids),
            }
            if from_html:
                # Recorded because a quote drawn from an HTML-extracted body is a
                # paraphrase of the original, and a reader of a citation should
                # be able to tell.
                metadata["body_from_html"] = True

            documents.append(
                Document(
                    source=SOURCE_GMAIL,
                    external_id=message.id,
                    title=message.subject(),
                    url=web_url(message.id),
                    content="\n".join(lines),
                    metadata=metadata,
                    timestamp=message.sent_at(),
                )
            )
        return documents
