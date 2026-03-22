"""GET /api/runs/{id}/events — the live SSE stream.

Driven through the real ASGI application rather than Django's test client, which
buffers a `StreamingHttpResponse` and would pass while the real thing does not
stream. `httpx.ASGITransport` buffers too — it awaits the app to completion
before returning — so the driver below feeds the app its own `send` callable and
hands each chunk back as the app emits it. That is what lets a test assert an
event arrived *before* the run reached its terminal event, and it exercises the
async generator, the middleware stack and the async ORM exactly as uvicorn does.
"""

from __future__ import annotations

import asyncio
import contextlib
import uuid
from collections.abc import Iterator
from typing import Any

import pytest
from asgiref.sync import SyncToAsync, sync_to_async
from django.db import connections

from cortex.api import events as events_module
from cortex.api.events import render_event
from cortex.models import AgentRun, Conversation, RunEvent, User

pytestmark = pytest.mark.django_db(transaction=True)


@pytest.fixture(autouse=True)
def _release_executor_connections() -> Iterator[None]:
    """Async ORM work runs on asgiref's shared executor thread, which keeps its
    own connection. Left open it holds the test database against teardown, so it
    is closed on that thread — connections are thread-local."""
    yield
    SyncToAsync.single_thread_executor.submit(connections.close_all).result()


# ------------------------------------------------------------- the driver --


class Stream:
    """One in-flight ASGI response, chunk by chunk."""

    def __init__(self) -> None:
        self.started: asyncio.Future[tuple[int, dict[str, str]]] = (
            asyncio.get_event_loop().create_future()
        )
        self.chunks: asyncio.Queue[bytes | None] = asyncio.Queue()
        self.disconnect = asyncio.Event()
        self.task: asyncio.Task[None] | None = None

    async def head(self) -> tuple[int, dict[str, str]]:
        return await asyncio.wait_for(self.started, timeout=5)

    async def chunk(self, timeout: float = 5.0) -> bytes | None:
        """The next body chunk, or None when the app closed the response."""
        return await asyncio.wait_for(self.chunks.get(), timeout=timeout)

    async def drain(self, timeout: float = 5.0) -> str:
        """Everything up to the close."""
        body = b""
        while True:
            part = await self.chunk(timeout)
            if part is None:
                return body.decode()
            body += part

    async def close(self) -> None:
        self.disconnect.set()
        if self.task is not None and not self.task.done():
            self.task.cancel()
            with contextlib.suppress(BaseException):
                await self.task


def _session_cookie(email: str) -> str:
    """A session cookie header for the user the stream should act as. The auth
    callable reads the same session store the sign-in endpoint writes."""
    from importlib import import_module

    from django.conf import settings

    from cortex.auth import SESSION_USER_KEY

    owner, _ = User.objects.get_or_create(email=email or str(settings.DEV_USER_EMAIL))
    engine = import_module(str(settings.SESSION_ENGINE))
    store = engine.SessionStore()
    store[SESSION_USER_KEY] = str(owner.id)
    store.save()
    return f"{settings.SESSION_COOKIE_NAME}={store.session_key}"


async def open_stream(
    path: str, headers: dict[str, str] | None = None, *, email: str = ""
) -> Stream:
    from config.asgi import application

    cookie = await sync_to_async(_session_cookie)(email)
    raw = [(b"host", b"localhost"), (b"cookie", cookie.encode())]
    raw += [(k.lower().encode(), v.encode()) for k, v in (headers or {}).items()]
    scope: dict[str, Any] = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "root_path": "",
        "headers": raw,
        "client": ("127.0.0.1", 12345),
        "server": ("localhost", 8000),
    }

    stream = Stream()
    body_sent = False

    async def receive() -> dict[str, Any]:
        nonlocal body_sent
        if not body_sent:
            body_sent = True
            return {"type": "http.request", "body": b"", "more_body": False}
        await stream.disconnect.wait()
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        if message["type"] == "http.response.start":
            headers_out = {
                key.decode().lower(): value.decode() for key, value in message.get("headers", [])
            }
            stream.started.set_result((message["status"], headers_out))
        elif message["type"] == "http.response.body":
            body = message.get("body", b"")
            if body:
                await stream.chunks.put(body)
            if not message.get("more_body", False):
                await stream.chunks.put(None)

    stream.task = asyncio.create_task(application(scope, receive, send))
    return stream


# ------------------------------------------------------------- fixtures ----


def _make_run(email: str, status: str) -> AgentRun:
    from django.conf import settings

    owner, _ = User.objects.get_or_create(email=email or str(settings.DEV_USER_EMAIL))
    conversation = Conversation.objects.create(user=owner, title="t")
    return AgentRun.objects.create(conversation=conversation, query="q", status=status)


async def a_run(status: str = "running", email: str = "") -> AgentRun:
    return await sync_to_async(_make_run)(email, status)


def _write(run: AgentRun, seq: int, event_type: str, payload: dict[str, Any]) -> None:
    RunEvent.objects.create(agent_run=run, seq=seq, type=event_type, payload=payload)


async def write(run: AgentRun, seq: int, event_type: str, payload: Any = None) -> None:
    await sync_to_async(_write)(run, seq, event_type, payload or {})


def blocks(body: str) -> list[list[str]]:
    return [block.splitlines() for block in body.split("\n\n") if block.strip()]


# ---------------------------------------------------------- the wire format --


def test_a_payload_with_a_literal_newline_becomes_two_data_lines() -> None:
    """JSON never contains a raw newline, but a stray one inside a data field
    desynchronizes every event after it, so the format must survive one."""
    rendered = render_event(7, "answer", '{"a":"one\ntwo"}')

    assert rendered == b'id: 7\nevent: answer\ndata: {"a":"one\ndata: two"}\n\n'


async def test_events_stream_as_id_event_data_triples_in_seq_order() -> None:
    run = await a_run(status="completed")
    await write(run, 1, "run_started", {"query": "q"})
    await write(run, 2, "llm_call", {"purpose": "agent_loop"})
    await write(run, 3, "run_finished", {"iterations": 1})

    stream = await open_stream(f"/api/runs/{run.id}/events")
    status, headers = await stream.head()
    body = await stream.drain()
    await stream.close()

    assert status == 200
    assert headers["content-type"] == "text/event-stream"
    assert blocks(body) == [
        ["id: 1", "event: run_started", 'data: {"query": "q"}'],
        ["id: 2", "event: llm_call", 'data: {"purpose": "agent_loop"}'],
        ["id: 3", "event: run_finished", 'data: {"iterations": 1}'],
    ]


async def test_the_stream_declares_itself_unbufferable() -> None:
    run = await a_run(status="completed")
    await write(run, 1, "run_finished", {})

    stream = await open_stream(f"/api/runs/{run.id}/events")
    _, headers = await stream.head()
    await stream.drain()
    await stream.close()

    assert headers["x-accel-buffering"] == "no"
    assert headers["cache-control"] == "no-cache"


# ------------------------------------------------------ streaming, not buffering --


async def test_events_arrive_before_the_run_reaches_its_terminal_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The property the whole ASGI stack was chosen for. Written as an ordering
    assertion rather than a timing one: the first chunk is read, and only then is
    the terminal event written, so a buffered implementation deadlocks here."""
    monkeypatch.setattr(events_module, "SSE_POLL_INTERVAL", 0.02)
    run = await a_run(status="running")
    await write(run, 1, "run_started", {"query": "q"})

    stream = await open_stream(f"/api/runs/{run.id}/events")
    await stream.head()

    first = await stream.chunk()
    assert first is not None and b"event: run_started" in first
    assert not await sync_to_async(
        RunEvent.objects.filter(agent_run=run, type="run_finished").exists
    )()

    await write(run, 2, "answer", {"answer": "done"})
    second = await stream.chunk()
    assert second is not None and b"event: answer" in second

    await write(run, 3, "run_finished", {"iterations": 1})
    third = await stream.chunk()
    assert third is not None and b"event: run_finished" in third
    assert await stream.chunk() is None

    await stream.close()


# ---------------------------------------------------------------- closing ----


@pytest.mark.parametrize("terminal", ["run_finished", "run_failed", "run_paused"])
async def test_the_stream_closes_on_a_terminal_event(
    monkeypatch: pytest.MonkeyPatch, terminal: str
) -> None:
    monkeypatch.setattr(events_module, "SSE_POLL_INTERVAL", 0.02)
    run = await a_run(status="running")
    await write(run, 1, terminal, {})

    stream = await open_stream(f"/api/runs/{run.id}/events")
    await stream.head()
    body = await stream.drain()
    await stream.close()

    assert blocks(body) == [["id: 1", f"event: {terminal}", "data: {}"]]


async def test_an_already_settled_run_drains_and_closes_rather_than_idling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A reconnect past the terminal event would otherwise idle against a
    finished run until the five-minute cap."""
    monkeypatch.setattr(events_module, "SSE_MAX_STREAM_AGE", 30.0)
    run = await a_run(status="completed")
    await write(run, 1, "run_started", {})

    stream = await open_stream(f"/api/runs/{run.id}/events")
    await stream.head()
    body = await asyncio.wait_for(stream.drain(), timeout=5)
    await stream.close()

    assert "event: run_started" in body


# ----------------------------------------------------------------- resume ----


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        ("3", ["id: 4"]),
        ("not-a-number", ["id: 1", "id: 2", "id: 3", "id: 4"]),
        ("-2", ["id: 1", "id: 2", "id: 3", "id: 4"]),
        ("0", ["id: 1", "id: 2", "id: 3", "id: 4"]),
    ],
)
async def test_last_event_id_resumes_after_that_seq(header: str, expected: list[str]) -> None:
    run = await a_run(status="completed")
    for seq in (1, 2, 3):
        await write(run, seq, "llm_call", {"iteration": seq})
    await write(run, 4, "run_finished", {})

    stream = await open_stream(f"/api/runs/{run.id}/events", {"Last-Event-ID": header})
    await stream.head()
    body = await stream.drain()
    await stream.close()

    assert [block[0] for block in blocks(body)] == expected


# -------------------------------------------------------------- ownership ----


async def test_a_foreign_run_404s_as_json_before_any_sse_header() -> None:
    """Asserted on the content type, which is what proves the ownership check
    ran before the stream's own headers were written."""
    run = await a_run(status="running", email="someone.else@example.com")

    stream = await open_stream(f"/api/runs/{run.id}/events")
    status, headers = await stream.head()
    body = await stream.drain()
    await stream.close()

    assert status == 404
    assert headers["content-type"].startswith("application/json")
    assert body == '{"error": "run not found"}'


async def test_an_unknown_run_404s() -> None:
    stream = await open_stream(f"/api/runs/{uuid.uuid4()}/events")
    status, _ = await stream.head()
    await stream.drain()
    await stream.close()

    assert status == 404


async def test_a_bad_uuid_is_a_bad_request() -> None:
    stream = await open_stream("/api/runs/not-a-uuid/events")
    status, _ = await stream.head()
    body = await stream.drain()
    await stream.close()

    assert status == 400
    assert body == '{"error": "run id must be a UUID"}'


# -------------------------------------------------------------- heartbeat ----


async def test_an_idle_run_gets_heartbeats_and_the_stream_closes_at_the_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(events_module, "SSE_POLL_INTERVAL", 0.02)
    monkeypatch.setattr(events_module, "SSE_HEARTBEAT_INTERVAL", 0.05)
    monkeypatch.setattr(events_module, "SSE_MAX_STREAM_AGE", 0.4)
    run = await a_run(status="running")

    stream = await open_stream(f"/api/runs/{run.id}/events")
    await stream.head()
    body = await asyncio.wait_for(stream.drain(), timeout=5)
    await stream.close()

    assert ": hb" in body
    assert body.count(": hb") >= 2
