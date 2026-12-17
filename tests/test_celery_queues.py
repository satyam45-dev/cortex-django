"""A worker started without -Q (as `make worker` does) must consume every queue
work is sent to, or approved writes and crawls sit in Redis forever."""

from __future__ import annotations

from config.celery import app
from cortex.tasks.names import AGENT_RUN_QUEUE, INDEX_SOURCE_QUEUE, WRITE_ACTION_QUEUE


def test_every_queue_work_is_sent_to_is_consumed_by_default() -> None:
    consumed = {queue.name for queue in app.amqp.queues.consume_from.values()}
    assert {AGENT_RUN_QUEUE, WRITE_ACTION_QUEUE, INDEX_SOURCE_QUEUE} <= consumed


def test_each_queue_has_its_own_routing_key() -> None:
    """A shared key would deliver one task to every queue bound with it."""
    queues = app.amqp.queues.consume_from.values()
    assert all(queue.routing_key == queue.name == queue.exchange.name for queue in queues)
