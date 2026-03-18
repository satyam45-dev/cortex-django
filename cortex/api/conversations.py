"""GET /api/conversations and GET /api/conversations/{id}/messages.

Ports `internal/api/conversations.go`. Together they are how a reopened
conversation gets its history back — and, through `agent_run_id`, how its [n]
markers stay clickable long after the SSE stream is gone.
"""

from __future__ import annotations

from datetime import datetime
from uuid import UUID

from django.http import HttpRequest
from ninja import Schema

from cortex.api.auth import current_user
from cortex.api.errors import BadRequest, NotFound
from cortex.api.router import api
from cortex.models import Conversation, Message


class ConversationResponse(Schema):
    """Mirrors `Conversation` in the frozen contract. `title` is `string | null`."""

    id: UUID
    title: str | None
    created_at: datetime
    updated_at: datetime


class MessageResponse(Schema):
    """Mirrors `Message` in the frozen contract.

    `agent_run_id` is null for user messages and for assistant messages recorded
    before the link existed; when set, it is how the frontend reaches
    `GET /api/runs/{id}/trace` to resolve that message's [n] markers.
    """

    id: UUID
    role: str
    content: str
    agent_run_id: UUID | None
    created_at: datetime


@api.get(
    "/conversations", response={200: list[ConversationResponse]}, url_name="list_conversations"
)
def list_conversations(request: HttpRequest) -> list[Conversation]:
    """Newest-updated first. Never null: an empty list is "no conversations yet",
    and making the frontend distinguish [] from null would be a bug factory."""
    user = current_user(request)
    return list(Conversation.objects.filter(user_id=user.id).order_by("-updated_at", "-created_at"))


@api.get(
    "/conversations/{conversation_id}/messages",
    response={200: list[MessageResponse]},
    url_name="list_conversation_messages",
)
def list_conversation_messages(request: HttpRequest, conversation_id: str) -> list[Message]:
    try:
        parsed = UUID(conversation_id)
    except (AttributeError, TypeError, ValueError) as exc:
        raise BadRequest("conversation id must be a UUID") from exc

    user = current_user(request)

    # Ownership through the same queryset predicate POST /api/chat uses. The same
    # answer for unknown and not-yours, so the endpoint does not confirm which
    # ids exist.
    if not Conversation.objects.filter(id=parsed, user_id=user.id).exists():
        raise NotFound("conversation not found")

    # (created_at, id): Django writes auto_now_add in Python, so two rows in one
    # transaction can share a timestamp.
    return list(Message.objects.filter(conversation_id=parsed).order_by("created_at", "id"))
