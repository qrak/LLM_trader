
from __future__ import annotations

import asyncio
import logging
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from src.dashboard.console_buffer import ConsoleBuffer
from src.dashboard.log_stream import LogStreamHandler
from src.dashboard.routers.console import ConsoleRouter
from src.dashboard.routers.ws_router import ConnectionManager

STATIC_DIR = Path(__file__).resolve().parents[2] / "src" / "dashboard" / "static"


class RecordingSocket:
    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []

    async def send_json(self, payload: dict[str, Any]) -> None:
        self.sent.append(payload)


def test_console_panel_imports_the_shell_dashboard_stream_version():
    main_js = (STATIC_DIR / "main.js").read_text(encoding="utf-8")
    console_js = (STATIC_DIR / "modules" / "console_panel.js").read_text(encoding="utf-8")
    shell_version = re.search(r"dashboard_stream\.js\?v=([0-9.]+)", main_js).group(1)
    console_version = re.search(r"dashboard_stream\.js\?v=([0-9.]+)", console_js).group(1)
    assert console_version == shell_version


def seeded(entries: dict[str, list[str]]) -> ConsoleBuffer:
    buffer = ConsoleBuffer()
    asyncio.run(buffer.seed(entries))
    return buffer


def test_a_foreign_origin_cannot_open_a_console_socket():
    manager = ConnectionManager(config=SimpleNamespace(DASHBOARD_ENABLE_CORS=False))
    socket = MagicMock()
    socket.client = SimpleNamespace(host="127.0.0.1")
    socket.headers = {"origin": "https://evil.example", "host": "semanticsignal.qrak.org"}
    socket.accept = AsyncMock()
    socket.close = AsyncMock()

    assert asyncio.run(manager.connect(socket)) is False
    socket.accept.assert_not_awaited()
    socket.close.assert_awaited_once()


def console_router(
    buffer: ConsoleBuffer,
    handler: LogStreamHandler | None = None,
    market_labels: dict[str, str] | None = None,
) -> ConsoleRouter:
    return ConsoleRouter(
        buffer=buffer,
        log_stream_handler=handler or LogStreamHandler(max_queue_size=10),
        logger=MagicMock(),
        connection_manager=ConnectionManager(),
        market_labels=market_labels,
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


def test_market_scoped_console_filters_live_pages_and_rejects_unknown_market(no_page_throttle):
    btc_id = "a" * 64
    eth_id = "b" * 64
    buffer = seeded({
        "2026_12_05": [
            "06.12.2026 10:00:01 +01:00 [INFO] app.py.run - [BTC/USDC 4h] btc line",
            "06.12.2026 10:00:02 +01:00 [INFO] app.py.run - [ETH/USDT 1h] eth line",
            "06.12.2026 10:00:03 +01:00 [INFO] app.py.run - [system] shared line",
            "06.12.2026 10:00:04 +01:00 [INFO] app.py.run - legacy untagged line",
        ]
    })
    router = console_router(buffer, market_labels={btc_id: "BTC/USDC 4h", eth_id: "ETH/USDT 1h"})
    app = FastAPI()
    app.include_router(router.router)

    with TestClient(app) as client:
        with client.websocket_connect(f"/api/console/live?market={btc_id}") as socket:
            index = socket.receive_json()
            assert index["days"][0]["lines"] == 2
            socket.send_json({"type": "page", "date": "2026_12_05"})
            page = socket.receive_json()
            assert page["total"] == 2
            assert [line.split("] ", 1)[1] for line in page["lines"]] == [
                "app.py.run - [BTC/USDC 4h] btc line",
                "app.py.run - [system] shared line",
            ]

        with pytest.raises(WebSocketDisconnect) as closed:
            with client.websocket_connect("/api/console/live?market=bad"):
                pass
        assert closed.value.code == 1008


async def test_market_scoped_console_stream_only_receives_that_market_and_system_lines():
    btc_id = "a" * 64
    eth_id = "b" * 64
    handler = LogStreamHandler(max_queue_size=10)
    router = console_router(
        ConsoleBuffer(), handler, market_labels={btc_id: "BTC/USDC 4h", eth_id: "ETH/USDT 1h"}
    )
    sid, queue = handler.subscribe(btc_id)
    socket = RecordingSocket()
    task = asyncio.create_task(router._stream(socket, queue, asyncio.Lock(), btc_id))
    try:
        for market_id, message in ((btc_id, "btc work"), (eth_id, "eth work"), ("", "shared work")):
            record = logging.LogRecord("Bot", logging.INFO, "", 0, message, (), None)
            record.market_id = market_id
            handler.emit(record)
        await wait_for_messages(socket, 2)
        lines = [message["line"] for message in socket.sent if message["type"] == "log"]
        assert any("btc work" in line for line in lines)
        assert any("shared work" in line for line in lines)
        assert not any("eth work" in line for line in lines)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        handler.unsubscribe(sid)
