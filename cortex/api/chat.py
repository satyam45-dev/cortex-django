"""POST /api/chat — record a question and queue the run that answers it.

Ports `internal/api/chat.go`.

The body is decoded by hand rather than through a Ninja request schema, and the
reason is the failure table in the contract: each rejection has an exact status
and an exact message, in a defined order, and three of them (the content type,
the size cap, the undecodable body) have to be decided *before* any schema could
run. Ninja's own validation failure is a 422 with a different shape, so routing
these through it would mean reshaping its output back into the contract anyway.
"""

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

# The zero UUID, rejected explicitly — see the comment in `_conversation_id`.
ZERO_UUID = UUID(int=0)


class ChatResponse(Schema):
    """The 202 body. Mirrors `ChatResponse` in the frozen contract.

    There is deliberately no `answer` field. An agent run makes a dozen LLM
    calls and several upstream round trips, which is far longer than a request
    should be held open — so the caller gets a run to poll and the work happens
    on the queue.
    """

    conversation_id: UUID
    run_id: UUID


@api.post("/chat", response={202: ChatResponse}, url_name="chat")
def create_chat(request: HttpRequest) -> Status[ChatResponse]:
    payload = _decode(request)
    message = _message(payload)
    conversation_id = _conversation_id(payload)

    user = current_user(request)
    enqueuer = get_enqueuer()

    with transaction.atomic():
        # Bring-your-own-key, checked before anything is created. A run without a
        # stored key would otherwise only fail in the worker, after a row and a
        # task exist; the worker still decrypts at execution time, so this is the
        # fail-fast rather than the source of truth.
        #
        # The body string is load-bearing: the client routes on it to
        # /settings?reason=llm_key_required, so it is exactly that — no
        # punctuation, no capitalisation.
        if not UserLLMKey.objects.filter(user_id=user.id).exists():
            raise Conflict("llm_key_required")

        # The same fail-fast for sources. An account that has connected nothing,
        # on a deployment with no demo workspace or without asking for it, has
        # nothing to search — so it gets routed to Connections rather than a run
        # row that exists only to fail. The string is routed on, like the one above.
        if not build_connection_service().has_sources(user.id):
            raise Conflict("no_sources_connected")

        # The LLM spend is the user's own key, but every run also consumes the
        # SERVER's Jira, Notion and Gmail quotas. The count is not serialisable
        # with the insert, so two concurrent requests can both pass at N-1 —
        # acceptable for a courtesy limit, and MAX_ITERATIONS bounds the hard
        # costs per run anyway. Saying that openly beats implying a guarantee
        # the query does not give.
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
    """Read and decode the request body, enforcing the transport-level rules.

    The content-type check is CSRF defence, not validation. Without it this
    endpoint is a CORS-"simple" request that any page the user happens to be
    visiting could POST cross-origin with no preflight at all, spending real
    money on LLM calls.
    """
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
    """Parse `conversation_id`, which is optional by absence and never by value.

    The Go version used `uuid.Nil` as the "not supplied" sentinel, and an
    explicit `"00000000-0000-0000-0000-000000000000"` in the body parsed to
    exactly that — indistinguishable from an absent field. So instead of 404ing
    a conversation that does not exist, it silently started a brand new one.
    Absence is `None` here, and the zero UUID is rejected on its own line.
    """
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


def _title(message: str) -> str:
    """The conversation title: the message, cut to 80 characters.

    Counted in characters and not bytes, so a title made of multi-byte text is
    not split through the middle of one.
    """
    if len(message) <= MAX_TITLE_CHARS:
        return message
    return message[:MAX_TITLE_CHARS].strip() + "…"
