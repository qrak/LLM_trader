
import asyncio
import json
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from src.platforms.binance_trade_stream import BinanceTradeStream, MarketPrint

NOW = datetime(2026, 12, 6, 12, 0, 0, tzinfo=timezone.utc)


def test_stream_url_targets_production_and_testnet():

    assert BinanceTradeStream.stream_url("BTC/USDC", sandbox=False) == (
        "wss://stream.binance.com:9443/ws/btcusdc@trade"
    )
    assert BinanceTradeStream.stream_url("BTC/USDC", sandbox=True) == (
        "wss://stream.testnet.binance.vision/ws/btcusdc@trade"
    )


def test_stream_symbol_flattens_the_pair():

    assert BinanceTradeStream.stream_symbol("BTC/USDC") == "btcusdc"
    assert BinanceTradeStream.stream_symbol("ETH/BTC") == "ethbtc"


def test_parse_message_reads_a_trade_print():

    message = json.dumps({"e": "trade", "p": "71000.5", "T": 1700000000000})

    assert BinanceTradeStream.parse_message(message) == MarketPrint(
        price=71000.5, timestamp_ms=1700000000000
    )


@pytest.mark.parametrize(
    "payload",
    [
        "not-json",
        "[]",
        json.dumps({"e": "aggTrade", "p": "1", "T": 1}),
        json.dumps({"e": "trade", "p": "0", "T": 1}),
        json.dumps({"e": "trade", "p": "-5", "T": 1}),
        json.dumps({"e": "trade", "p": "nan", "T": 1}),
        json.dumps({"e": "trade", "p": "1", "T": 0}),
        json.dumps({"e": "trade", "p": True, "T": 1}),
        json.dumps({"e": "trade", "p": "1", "T": True}),
        json.dumps({"e": "trade", "p": None, "T": 1}),
        json.dumps({"e": "trade", "p": "1"}),
    ],
)
def test_parse_message_rejects_non_trade_payloads(payload):

    assert BinanceTradeStream.parse_message(payload) is None


def test_a_print_is_fresh_inside_the_window_and_after_a_future_skew():

    fresh = MarketPrint(price=1.0, timestamp_ms=int(NOW.timestamp() * 1000) - 5_000)
    stale = MarketPrint(price=1.0, timestamp_ms=int(NOW.timestamp() * 1000) - 30_000)
    future = MarketPrint(price=1.0, timestamp_ms=int(NOW.timestamp() * 1000) + 2_000)
    too_far_future = MarketPrint(price=1.0, timestamp_ms=int(NOW.timestamp() * 1000) + 60_000)

    assert fresh.is_fresh(NOW, 15.0) is True
    assert stale.is_fresh(NOW, 15.0) is False
    assert future.is_fresh(NOW, 15.0) is True
    assert too_far_future.is_fresh(NOW, 15.0) is False
    assert fresh.age_seconds(NOW) == pytest.approx(5.0)


async def test_the_stream_reads_a_loopback_trade_print(monkeypatch):

    monkeypatch.setattr("src.platforms.binance_trade_stream.RECONNECT_MIN_SECONDS", 0.01)

    connections: list[int] = []

    async def handler(request):
        connections.append(1)
        socket = web.WebSocketResponse()
        await socket.prepare(request)
        await socket.send_str(json.dumps({"e": "trade", "p": "71000.5", "T": 1700000000000}))
        await asyncio.sleep(0.05)
        await socket.close()
        return socket

    app = web.Application()
    app.router.add_get("/ws/btcusdc@trade", handler)
    server = TestServer(app)
    await server.start_server()
    monkeypatch.setattr(
        BinanceTradeStream,
        "stream_url",
        staticmethod(lambda symbol, sandbox: str(server.make_url("/ws/btcusdc@trade"))),
    )
    received: list[MarketPrint] = []

    async def collect(print_: MarketPrint) -> None:
        received.append(print_)

    stream = BinanceTradeStream(MagicMock(), "BTC/USDC", on_print=collect)
    try:
        await stream.start()
        await _wait_for(lambda: stream.latest() is not None, timeout=5.0)
        assert stream.latest() == MarketPrint(price=71000.5, timestamp_ms=1700000000000)
        await _wait_for(lambda: connections, timeout=5.0)
        await _wait_for(lambda: len(connections) >= 2, timeout=6.0)
    finally:
        await stream.stop()
        await server.close()

    assert received[0].price == 71000.5


async def test_start_is_idempotent_and_stop_closes_the_task(monkeypatch):

    async def handler(request):
        socket = web.WebSocketResponse()
        await socket.prepare(request)
        return socket

    app = web.Application()
    app.router.add_get("/ws/btcusdc@trade", handler)
    server = TestServer(app)
    await server.start_server()
    monkeypatch.setattr(
        BinanceTradeStream,
        "stream_url",
        staticmethod(lambda symbol, sandbox: str(server.make_url("/ws/btcusdc@trade"))),
    )
    stream = BinanceTradeStream(MagicMock(), "BTC/USDC")
    try:
        await stream.start()
        first = stream._task
        await stream.start()
        assert stream._task is first
    finally:
        await stream.stop()
        await stream.stop()
        await server.close()

    assert stream._task is None


async def test_a_collector_failure_does_not_kill_the_stream(monkeypatch):

    async def handler(request):
        socket = web.WebSocketResponse()
        await socket.prepare(request)
        await socket.send_str(json.dumps({"e": "trade", "p": "1", "T": 1700000000000}))
        await socket.send_str(json.dumps({"e": "trade", "p": "2", "T": 1700000000001}))
        await asyncio.sleep(0.2)
        return socket

    app = web.Application()
    app.router.add_get("/ws/btcusdc@trade", handler)
    server = TestServer(app)
    await server.start_server()
    monkeypatch.setattr(
        BinanceTradeStream,
        "stream_url",
        staticmethod(lambda symbol, sandbox: str(server.make_url("/ws/btcusdc@trade"))),
    )
    failing = AsyncMock(side_effect=RuntimeError("dashboard down"))
    stream = BinanceTradeStream(MagicMock(), "BTC/USDC", on_print=failing)
    try:
        await stream.start()
        await _wait_for(lambda: stream.latest() is not None and stream.latest().price == 2, timeout=5.0)
    finally:
        await stream.stop()
        await server.close()

    assert failing.await_count >= 1


async def _wait_for(predicate, timeout: float) -> None:

    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError("condition was not met in time")
        await asyncio.sleep(0.02)
