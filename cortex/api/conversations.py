"""GET /api/conversations and GET /api/conversations/{id}/messages."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any
from uuid import UUID

from django.db.models import Q
from django.http import HttpRequest
from django.utils import timezone
from ninja import Schema

from cortex.api.auth import current_user
from cortex.api.errors import BadRequest, NotFound
from cortex.api.router import api
from cortex.models import AgentRun, Conversation, Message


class ConversationResponse(Schema):
    """Mirrors `Conversation` in the frozen contract. `title` is `string | null`."""

    id: UUID
    title: str | None
    created_at: datetime
    updated_at: datetime
    # The run still in progress (or awaiting approval) here, so a reopened page
    # can reattach. Omitted, not null, when nothing is in progress.
    active_run_id: UUID | None = None


class MessageResponse(Schema):
    """Mirrors `Message` in the frozen contract."""

    id: UUID
    role: str
    content: str
    agent_run_id: UUID | None
    created_at: datetime


@api.get("/conversations", response={200: list[dict[str, Any]]}, url_name="list_conversations")
def list_conversations(request: HttpRequest) -> list[dict[str, Any]]:
    """Newest-updated first. Never null: an empty list is "no conversations yet",
    and making the frontend distinguish [] from null would be a bug factory."""
    user = current_user(request)
    active = _active_runs(user.id)
    out = []
    for conversation in Conversation.objects.filter(user_id=user.id).order_by(
        "-updated_at", "-created_at"
    ):
        row = ConversationResponse.model_validate(conversation).model_dump(mode="json")
        run_id = active.get(conversation.id)
        if run_id is None:
            del row["active_run_id"]  # omitted, unlike title, which is null-or-string
        else:
            row["active_run_id"] = str(run_id)
        out.append(row)
    return out


def _active_runs(user_id: UUID) -> dict[UUID, UUID]:
    """Conversation -> its newest run still in progress."""
    rows = (
        AgentRun.objects.filter(
            conversation__user_id=user_id,
            status__in=["pending", "running", "awaiting_approval"],
        )
        .filter(
            Q(status="awaiting_approval") | Q(created_at__gt=timezone.now() - timedelta(minutes=30))
        )
        .order_by("-created_at")
        .values_list("conversation_id", "id")
    )
    active: dict[UUID, UUID] = {}
    for conversation_id, run_id in rows:
        active.setdefault(conversation_id, run_id)
    return active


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

    # Ownership through the same queryset predicate POST /api/chat uses; unknown
    # and not-yours answer alike, so no id is confirmed to exist.
    if not Conversation.objects.filter(id=parsed, user_id=user.id).exists():
        raise NotFound("conversation not found")

    # (created_at, id): Django writes auto_now_add in Python, so two rows in one
    # transaction can share a timestamp.
    return list(Message.objects.filter(conversation_id=parsed).order_by("created_at", "id"))
