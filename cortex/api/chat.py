"""POST /api/chat — record a question and queue the run that answers it."""

from __future__ import annotations

import json
import logging
from datetime import timedelta
from typing import Any
from uuid import UUID

from django.conf import settings
from django.core.exceptions import RequestDataTooBig
from django.db import transaction
from django.http import HttpRequest
from django.utils import timezone
from ninja import Schema, Status

from cortex.api.auth import current_user
from cortex.api.errors import (
    ApiError,
    BadRequest,
    Conflict,
    NotFound,
    PayloadTooLarge,
    UnsupportedMediaType,
)
from cortex.api.router import api
from cortex.connections import build_connection_service
from cortex.models import AgentRun, Conversation, Message, UserLLMKey
from cortex.tasks import get_enqueuer

logger = logging.getLogger(__name__)

# Caps the conversation title derived from the first message.
MAX_TITLE_CHARS = 80

# Caps the body before validation can reject it; DATA_UPLOAD_MAX_MEMORY_SIZE
# matches so Django's guard and this one agree.
MAX_REQUEST_BYTES = 64 * 1024

# Not a one-off cost: the stored message is replayed on every later turn and
# every loop iteration.
MAX_MESSAGE_CHARS = 8000

VALID_SOURCES = ("jira", "notion", "gmail")

# The zero UUID, rejected explicitly — see the comment in `_conversation_id`.
ZERO_UUID = UUID(int=0)


class ChatResponse(Schema):
    """The 202 body. Mirrors `ChatResponse` in the frozen contract."""

    conversation_id: UUID
    run_id: UUID


@api.post("/chat", response={202: ChatResponse}, url_name="chat")
def create_chat(request: HttpRequest) -> Status[ChatResponse]:
    payload = _decode(request)
    message = _message(payload)
    conversation_id = _conversation_id(payload)
    sources = _sources(payload)

    user = current_user(request)
    enqueuer = get_enqueuer()

    with transaction.atomic():
        # Fail fast rather than leave the worker to fail on a row that exists;
        # the body string is routed on by the client, so it is exactly that.
        if not UserLLMKey.objects.filter(user_id=user.id).exists():
            raise Conflict("llm_key_required")

        # Nothing connected means nothing to search — route to Connections
        # rather than create a run row that only exists to fail.
        if not build_connection_service().has_sources(user.id):
            raise Conflict("no_sources_connected")

        # A courtesy cap on the server's own Jira/Notion/Gmail quotas. The count
        # is not serialisable with the insert, so concurrent requests can pass at N-1.
        if settings.RUNS_PER_USER_PER_HOUR > 0:
            recent = AgentRun.objects.filter(
                conversation__user_id=user.id,
                created_at__gt=timezone.now() - timedelta(hours=1),
            ).count()
            if recent >= settings.RUNS_PER_USER_PER_HOUR:
                raise ApiError(
                    429,
                    f"run limit reached ({settings.RUNS_PER_USER_PER_HOUR} per hour) — "
                    "try again later",
                )

        if conversation_id is None:
            conversation = Conversation.objects.create(user_id=user.id, title=_title(message))
        else:
            # Ownership belongs in the queryset: fetch-then-compare is one forgotten
            # line away from an IDOR.
            try:
                conversation = Conversation.objects.get(id=conversation_id, user_id=user.id)
            except Conversation.DoesNotExist as exc:
                raise NotFound("conversation not found") from exc

        Message.objects.create(conversation=conversation, role="user", content=message)
        run = AgentRun.objects.create(
            conversation=conversation,
            query=message,
            status="pending",
            model=settings.LLM_MODEL,
            sources=sources,
        )
        run_id = run.id

        # Deferred so nothing is queued against a rolled-back row. The reverse
        # window — committed row, no job — is what the sweep closes.
        transaction.on_commit(lambda: enqueuer.enqueue_agent_run(run_id))

    logger.info(
        "chat: run enqueued",
        extra={"run_id": str(run_id), "conversation_id": str(conversation.id)},
    )
    return Status(202, ChatResponse(conversation_id=conversation.id, run_id=run_id))


def _decode(request: HttpRequest) -> dict[str, Any]:
    """Read and decode the request body, enforcing the transport-level rules."""
    if request.content_type != "application/json":
        raise UnsupportedMediaType()

    try:
        raw = request.body
    except RequestDataTooBig as exc:
        raise PayloadTooLarge() from exc
    if len(raw) > MAX_REQUEST_BYTES:
        raise PayloadTooLarge()

    try:
        decoded = json.loads(raw)
    except (UnicodeDecodeError, ValueError) as exc:
        raise BadRequest("invalid JSON body") from exc
    if not isinstance(decoded, dict):
        raise BadRequest("invalid JSON body")
    # Go decodes `sources` into []string, so a wrong type is a decode error there.
    raw_sources = decoded.get("sources")
    if raw_sources is not None and not (
        isinstance(raw_sources, list) and all(isinstance(s, str) for s in raw_sources)
    ):
        raise BadRequest("invalid JSON body")
    return decoded


def _message(payload: dict[str, Any]) -> str:
    raw = payload.get("message")
    message = raw.strip() if isinstance(raw, str) else ""
    if not message:
        raise BadRequest("message is required")
    if len(message) > MAX_MESSAGE_CHARS:
        raise BadRequest(f"message must be at most {MAX_MESSAGE_CHARS} characters")
    return message


def _conversation_id(payload: dict[str, Any]) -> UUID | None:
    """Parse `conversation_id`, which is optional by absence and never by value."""
    raw = payload.get("conversation_id")
    if raw is None or raw == "":
        return None
    if not isinstance(raw, str):
        raise BadRequest("conversation_id must be a UUID")
    try:
        conversation_id = UUID(raw)
    except (AttributeError, TypeError, ValueError) as exc:
        raise BadRequest("conversation_id must be a UUID") from exc
    if conversation_id == ZERO_UUID:
        raise BadRequest("conversation_id must not be the zero UUID")
    return conversation_id


def _sources(payload: dict[str, Any]) -> list[str] | None:
    """The sources this question is limited to, sorted and deduped. Absent means
    every source; an empty list is refused rather than read as "none"."""
    raw = payload.get("sources")
    if raw is None:
        return None
    out: list[str] = []
    for item in raw:
        source = item.strip().lower()
        if source not in VALID_SOURCES:
            raise BadRequest(f"unknown source {json.dumps(source)}: use jira, notion or gmail")
        if source not in out:
            out.append(source)
    if not out:
        raise BadRequest("sources must name at least one of jira, notion or gmail")
    return sorted(out)


def _title(message: str) -> str:
    """The conversation title: the message cut to 80 characters."""
    if len(message) <= MAX_TITLE_CHARS:
        return message
    return message[:MAX_TITLE_CHARS].strip() + "…"
