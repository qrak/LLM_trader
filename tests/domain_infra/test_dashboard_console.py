
from __future__ import annotations

import asyncio
import logging
from typing import Any
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from src.dashboard.console_buffer import ConsoleBuffer
from src.dashboard.log_stream import LogStreamHandler
from src.dashboard.routers.console import ConsoleRouter
from src.dashboard.routers.ws_router import ConnectionManager


class RecordingSocket:
    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []

    async def send_json(self, payload: dict[str, Any]) -> None:
        self.sent.append(payload)


def seeded(entries: dict[str, list[str]]) -> ConsoleBuffer:
    buffer = ConsoleBuffer()
    asyncio.run(buffer.seed(entries))
    return buffer


def console_router(buffer: ConsoleBuffer, handler: LogStreamHandler | None = None) -> ConsoleRouter:
    return ConsoleRouter(
        buffer=buffer,
        log_stream_handler=handler or LogStreamHandler(max_queue_size=10),
        logger=MagicMock(),
        connection_manager=ConnectionManager(),
    )


def console_app(buffer: ConsoleBuffer) -> FastAPI:
    app = FastAPI()
    app.include_router(console_router(buffer).router)
    return app


async def wait_for_messages(socket: RecordingSocket, count: int) -> None:
    for _ in range(200):
        if len(socket.sent) >= count:
            return
        await asyncio.sleep(0.01)
    raise AssertionError(f"expected {count} messages, got {socket.sent}")


@pytest.fixture
def no_page_throttle(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("src.dashboard.routers.console.PAGE_REQUEST_INTERVAL_SECONDS", 0.0)


async def test_seeding_prepends_history_and_keeps_live_lines():

    buffer = ConsoleBuffer()
    buffer.append("live line")

    await buffer.seed({buffer.today: ["file line"]})

    assert buffer.lines_for(buffer.today) == ["file line", "live line"]
    assert buffer.signature() == (buffer.today,)
    assert buffer.days()[0]["label"] == "Today"


def test_the_socket_pushes_a_day_index_and_serves_a_requested_day(no_page_throttle):

    buffer = ConsoleBuffer()
    asyncio.run(buffer.seed({"2026_12_05": ["older line"], buffer.today: ["today line"]}))

    with TestClient(console_app(buffer)) as client:
        with client.websocket_connect("/api/console/live") as socket:
            index = socket.receive_json()
            assert index["type"] == "pages"
            assert index["today"] == buffer.today
            assert [day["date"] for day in index["days"]] == [buffer.today, "2026_12_05"]
            assert index["days"][0]["label"] == "Today"
            assert index["days"][1]["label"] == "2026-12-05"

            socket.send_json({"type": "page", "date": "2026_12_05"})
            page = socket.receive_json()

            assert page["type"] == "page"
            assert page["lines"] == ["older line"]
            assert page["total"] == 1
            assert page["returned"] == 1


def test_an_unknown_day_is_an_error_and_never_a_path(no_page_throttle):

    buffer = seeded({})

    with TestClient(console_app(buffer)) as client:
        with client.websocket_connect("/api/console/live") as socket:
            socket.receive_json()
            socket.send_json({"type": "page", "date": "../../etc/passwd"})

            page = socket.receive_json()

            assert page["type"] == "page"
            assert page["error"] == "unknown day"
            assert page["lines"] == []


def test_malformed_requests_are_ignored(no_page_throttle):

    buffer = seeded({"2026_12_05": ["older line"]})

    with TestClient(console_app(buffer)) as client:
        with client.websocket_connect("/api/console/live") as socket:
            socket.receive_json()
            socket.send_text("not json")
            socket.send_json({"type": "page", "date": 7})
            socket.send_json({"type": "pages"})
            socket.send_json({"type": "page", "date": "2026_12_05"})

            page = socket.receive_json()

            assert page["type"] == "page"
            assert page["lines"] == ["older line"]


def test_two_page_requests_are_both_served(monkeypatch: pytest.MonkeyPatch):

    monkeypatch.setattr("src.dashboard.routers.console.PAGE_REQUEST_INTERVAL_SECONDS", 0.05)
    buffer = seeded({"2026_12_05": ["older line"], "2026_12_04": ["oldest line"]})

    with TestClient(console_app(buffer)) as client:
        with client.websocket_connect("/api/console/live") as socket:
            socket.receive_json()
            socket.send_json({"type": "page", "date": "2026_12_05"})
            socket.send_json({"type": "page", "date": "2026_12_04"})

            first = socket.receive_json()
            second = socket.receive_json()

            assert first["lines"] == ["older line"]
            assert second["lines"] == ["oldest line"]


def test_page_requests_are_capped_per_connection(monkeypatch: pytest.MonkeyPatch):

    monkeypatch.setattr("src.dashboard.routers.console.PAGE_REQUEST_INTERVAL_SECONDS", 0.0)
    monkeypatch.setattr("src.dashboard.routers.console.PAGE_REQUESTS_PER_CONNECTION", 1)
    buffer = seeded({})

    with TestClient(console_app(buffer)) as client:
        with client.websocket_connect("/api/console/live") as socket:
            socket.receive_json()
            socket.send_json({"type": "page", "date": "2026_12_05"})
            assert socket.receive_json()["type"] == "page"

            socket.send_json({"type": "page", "date": "2026_12_05"})
            with pytest.raises(WebSocketDisconnect) as closed:
                socket.receive_json()

            assert closed.value.code == 1008


def test_a_large_day_is_truncated_to_the_byte_budget(monkeypatch: pytest.MonkeyPatch):

    monkeypatch.setattr("src.dashboard.routers.console.MAX_PAGE_BYTES", 50)
    buffer = ConsoleBuffer()
    asyncio.run(buffer.seed({"2026_12_05": ["a" * 20, "b" * 20, "c" * 20]}))

    payload = console_router(buffer)._page_payload("2026_12_05")

    assert payload["total"] == 3
    assert payload["returned"] == 2
    assert payload["lines"] == ["b" * 20, "c" * 20]


def test_the_console_data_has_no_http_route():

    with TestClient(console_app(seeded({}))) as client:
        assert client.get("/api/console/pages").status_code == 404
        assert client.get("/api/console/page/0").status_code == 404


async def test_a_new_day_pushes_a_fresh_index_before_the_line(monkeypatch: pytest.MonkeyPatch):

    buffer = ConsoleBuffer()
    await buffer.seed({"2026_12_05": ["old line"]})
    handler = LogStreamHandler(max_queue_size=10)
    router = console_router(buffer, handler)
    sid, queue = handler.subscribe()
    socket = RecordingSocket()
    task = asyncio.create_task(router._stream(socket, queue, asyncio.Lock()))
    try:
        await asyncio.sleep(0.05)
        monkeypatch.setattr("src.dashboard.console_buffer.day_stamp", lambda: "2026_12_06")
        buffer.append("fresh line")
        handler.emit(logging.LogRecord("Bot", logging.INFO, "", 0, "fresh line", (), None))

        await wait_for_messages(socket, 2)

        assert socket.sent[0]["type"] == "pages"
        assert socket.sent[0]["today"] == "2026_12_06"
        assert socket.sent[1]["type"] == "log"
        assert "fresh line" in socket.sent[1]["line"]
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        handler.unsubscribe(sid)
