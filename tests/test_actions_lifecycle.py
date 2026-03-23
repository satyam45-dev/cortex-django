"""The one-way lifecycle table, the content-derived idempotency key, and the
per-user writer registry."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest

from cortex.actions import (
    STATUS_APPROVED,
    STATUS_EXECUTED,
    STATUS_EXECUTING,
    STATUS_EXPIRED,
    STATUS_FAILED,
    STATUS_PENDING,
    STATUS_REJECTED,
    TRANSITIONS,
    ActionRegistry,
    can_transition,
    cutoff,
    expired,
    idempotency_key,
    terminal,
)
from cortex.tools.write import WriteOutcome

ALL_STATUSES = (
    STATUS_PENDING,
    STATUS_APPROVED,
    STATUS_REJECTED,
    STATUS_EXECUTING,
    STATUS_EXECUTED,
    STATUS_FAILED,
    STATUS_EXPIRED,
)

LEGAL = {
    (STATUS_PENDING, STATUS_APPROVED),
    (STATUS_PENDING, STATUS_REJECTED),
    (STATUS_PENDING, STATUS_EXPIRED),
    (STATUS_APPROVED, STATUS_EXECUTING),
    (STATUS_EXECUTING, STATUS_EXECUTED),
    (STATUS_EXECUTING, STATUS_FAILED),
}


def test_every_legal_transition_passes_and_every_illegal_one_fails() -> None:
    """The full 7x7 sweep — the lifecycle is one-way and nothing else is legal."""
    for frm in ALL_STATUSES:
        for to in ALL_STATUSES:
            assert can_transition(frm, to) is ((frm, to) in LEGAL), f"{frm} -> {to}"


def test_transition_table_covers_every_status() -> None:
    assert set(TRANSITIONS) == set(ALL_STATUSES)


def test_terminal_is_exactly_the_four_end_states() -> None:
    terminals = {status for status in ALL_STATUSES if terminal(status)}
    assert terminals == {STATUS_REJECTED, STATUS_EXECUTED, STATUS_FAILED, STATUS_EXPIRED}


def test_terminal_is_false_for_an_unknown_status() -> None:
    assert terminal("banana") is False


# ------------------------------------------------------------ idempotency --


def test_key_is_stable_across_key_ordering_and_whitespace() -> None:
    run_id = uuid4()
    one = idempotency_key(run_id, "gmail.send", '{"to":["a@x"],"subject":"hi"}')
    two = idempotency_key(run_id, "gmail.send", '{ "subject" : "hi",\n  "to" : ["a@x"] }')
    assert one == two


def test_key_differs_when_the_run_differs() -> None:
    payload = '{"to":["a@x"]}'
    assert idempotency_key(uuid4(), "gmail.send", payload) != idempotency_key(
        uuid4(), "gmail.send", payload
    )


def test_key_differs_when_the_action_differs() -> None:
    run_id = uuid4()
    payload = '{"key":"ATLAS-1"}'
    assert idempotency_key(run_id, "jira.add_comment", payload) != idempotency_key(
        run_id, "jira.update_issue", payload
    )


def test_key_differs_when_the_payload_differs() -> None:
    run_id = uuid4()
    assert idempotency_key(run_id, "gmail.send", '{"to":["a@x"]}') != idempotency_key(
        run_id, "gmail.send", '{"to":["b@x"]}'
    )


# ------------------------------------------------------------------- ttl --


def test_expired_compares_against_the_ttl() -> None:
    now = datetime(2026, 9, 14, 12, 0, tzinfo=UTC)
    ttl = timedelta(hours=24)
    assert expired(now - timedelta(hours=25), ttl, now) is True
    assert expired(now - timedelta(hours=23), ttl, now) is False


def test_a_non_positive_ttl_disables_expiry() -> None:
    now = datetime(2026, 9, 14, 12, 0, tzinfo=UTC)
    assert expired(now - timedelta(days=400), timedelta(0), now) is False


def test_cutoff_is_the_oldest_still_decidable_proposal() -> None:
    now = datetime(2026, 9, 14, 12, 0, tzinfo=UTC)
    assert cutoff(timedelta(hours=24), now) == now - timedelta(hours=24)


def test_cutoff_with_expiry_disabled_admits_every_real_timestamp() -> None:
    now = datetime(2026, 9, 14, 12, 0, tzinfo=UTC)
    assert cutoff(timedelta(0), now) < datetime(1, 1, 2, tzinfo=UTC)


# -------------------------------------------------------------- registry --


class _Writer:
    def __init__(self, action: str) -> None:
        self._action = action

    def action(self) -> str:
        return self._action

    def execute(self, payload: str) -> WriteOutcome:
        return WriteOutcome(summary="done", detail={"payload": payload})


def test_registry_resolves_an_action_to_its_writer() -> None:
    registry = ActionRegistry(_Writer("gmail.send"), _Writer("jira.create_issue"))
    assert registry.get("gmail.send") is not None
    assert registry.names() == ["gmail.send", "jira.create_issue"]
    assert len(registry) == 2


def test_an_unknown_action_resolves_to_none_rather_than_raising() -> None:
    assert ActionRegistry().get("gmail.send") is None


def test_registry_rejects_a_duplicate_action_name() -> None:
    with pytest.raises(ValueError, match="duplicate writer"):
        ActionRegistry(_Writer("gmail.send"), _Writer("gmail.send"))


def test_registry_rejects_an_empty_action_name() -> None:
    with pytest.raises(ValueError, match="empty action name"):
        ActionRegistry(_Writer(""))
