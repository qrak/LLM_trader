from __future__ import annotations

import asyncio
from collections.abc import Callable
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from src.dashboard.dashboard_state import DashboardState
from src.dashboard.routers.monitor import MonitorRouter
from src.dashboard.routers.performance import PerformanceRouter
from src.dashboard.stream import DashboardStream


def make_config(tmp_path, *, pair: str = "BTC/USDC", timeframe: str = "4h", minutes: int = 240):
    return SimpleNamespace(
        CRYPTO_PAIR=pair,
        TIMEFRAME=timeframe,
        TIMEFRAME_MINUTES=minutes,
        MARKET=SimpleNamespace(exchange="binance"),
        DATA_DIR=str(tmp_path),
        DEMO_QUOTE_CAPITAL=10000.0,
        TRANSACTION_FEE_PERCENT=0.00075,
        PROVIDER="googleai",
        MARKET_TYPE="spot",
        EXCHANGE_SANDBOX=False,
    )


class FakeExchange:
    def __init__(self, handler):
        self.handler = handler
        self.calls = []

    async def fetch_ohlcv(self, symbol: str, timeframe: str, limit: int):
        self.calls.append((symbol, timeframe, limit))
        result = self.handler(symbol, timeframe, limit)
        if isinstance(result, BaseException):
            raise result
        if asyncio.iscoroutine(result):
            return await result
        return result


class FakeExchangeManager:
    def __init__(self, exchange: FakeExchange):
        self.exchange = exchange
        self.lookups = []

    async def find_symbol_on(self, venue: str, symbol: str):
        self.lookups.append((venue, symbol))
        return self.exchange


def chart_router(tmp_path, exchange: FakeExchange, *, pair: str = "BTC/USDC", timeframe: str = "4h", minutes: int = 240):
    state = DashboardState()
    config = make_config(tmp_path, pair=pair, timeframe=timeframe, minutes=minutes)
    router = PerformanceRouter(
        config=config,
        logger=MagicMock(),
        dashboard_state=state,
        exchange_manager=FakeExchangeManager(exchange),
    )
    return router, state, config


def candle(price: float = 100.0):
    return [[1_700_000_000_000, price, price + 1, price - 1, price, 10]]


def use_clock(monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr("src.dashboard.dashboard_state.time.time", lambda: clock[0])
    return clock


async def test_price_chart_ten_concurrent_reads_share_one_exchange_fetch(tmp_path):
    started = asyncio.Event()
    release = asyncio.Event()

    async def fetch(_symbol, _timeframe, _limit):
        started.set()
        await release.wait()
        return candle()

    exchange = FakeExchange(fetch)
    router, _state, _config = chart_router(tmp_path, exchange)
    tasks = [asyncio.create_task(router.get_price_chart("4h")) for _ in range(10)]
    await asyncio.wait_for(started.wait(), timeout=2.0)
    release.set()
    results = await asyncio.wait_for(asyncio.gather(*tasks), timeout=2.0)

    assert len(exchange.calls) == 1
    assert all(result == results[0] and result["available"] for result in results)


async def test_price_chart_cache_separates_markets_and_timeframes(tmp_path):
    exchange = FakeExchange(lambda symbol, _timeframe, _limit: candle(100.0 if symbol == "BTC/USDC" else 200.0))
    btc, _btc_state, _btc_config = chart_router(tmp_path, exchange, pair="BTC/USDC")
    eth, _eth_state, _eth_config = chart_router(tmp_path, exchange, pair="ETH/USDC")

    btc_1h = await btc.get_price_chart("1h")
    btc_4h = await btc.get_price_chart("4h")
    eth_1h = await eth.get_price_chart("1h")
    assert len(exchange.calls) == 3
    assert [c[1] for c in exchange.calls] == ["1h", "4h", "1h"]
    assert (btc_1h["pair"], btc_1h["timeframe"]) == ("BTC/USDC", "1h")
    assert btc_4h["timeframe"] == "4h"
    assert eth_1h["pair"] == "ETH/USDC"
    assert btc_1h["candles"][0]["c"] == 100.0
    assert eth_1h["candles"][0]["c"] == 200.0

    await btc.get_price_chart("1h")
    await btc.get_price_chart("4h")
    await eth.get_price_chart("1h")
    assert len(exchange.calls) == 3


async def test_price_chart_caches_empty_and_error_results_for_ten_seconds(tmp_path, monkeypatch):
    clock = use_clock(monkeypatch)
    outcome = [[], RuntimeError("exchange down"), candle()]

    def fetch(_symbol, _timeframe, _limit):
        return outcome.pop(0)

    exchange = FakeExchange(fetch)
    router, _state, _config = chart_router(tmp_path, exchange)

    empty = await router.get_price_chart("4h")
    assert empty["available"] is False
    assert empty["candles"] == []
    assert empty["reason"] == ""
    assert await router.get_price_chart("4h") == empty
    assert len(exchange.calls) == 1

    clock[0] += 10.001
    failed = await router.get_price_chart("4h")
    assert failed["available"] is False
    assert failed["reason"] == "Market data unavailable"
    assert set(failed) == {"pair", "timeframe", "timeframes", "days", "available", "reason", "candles", "trades"}
    assert await router.get_price_chart("4h") == failed
    assert len(exchange.calls) == 2

    clock[0] += 10.001
    loaded = await router.get_price_chart("4h")
    assert loaded["available"] is True
    assert len(loaded["candles"]) == 1
    await router.get_price_chart("4h")
    assert len(exchange.calls) == 3


async def test_price_chart_keeps_existing_ttl_and_expires(tmp_path, monkeypatch):
    clock = use_clock(monkeypatch)
    exchange = FakeExchange(lambda *_args: candle())
    router, _state, _config = chart_router(tmp_path, exchange, minutes=4)

    await router.get_price_chart("4h")
    clock[0] += 239.999
    await router.get_price_chart("4h")
    assert len(exchange.calls) == 1
    clock[0] += 0.002
    await router.get_price_chart("4h")
    assert len(exchange.calls) == 2


async def test_price_chart_http_and_websocket_share_one_in_flight_fetch(tmp_path):
    started = asyncio.Event()
    release = asyncio.Event()

    async def fetch(_symbol, _timeframe, _limit):
        started.set()
        await release.wait()
        return candle()

    exchange = FakeExchange(fetch)
    router, state, config = chart_router(tmp_path, exchange)

    class Brain:
        async def get_brain_status(self):
            return {}

    class Monitor:
        async def get_api_costs(self):
            return {}

    account = SimpleNamespace(
        report=lambda: {
            "account": {"initial_capital": 1000.0},
            "stats": {},
            "pairs": [],
            "equity": [],
            "trades": [],
        }
    )
    panel = SimpleNamespace(market_id="market", config=config, dashboard_state=state, account=account)
    stream = DashboardStream(
        [panel],
        {"market": {"performance": router, "brain": Brain(), "monitor": Monitor()}},
        config,
        MagicMock(),
    )
    app = FastAPI()
    app.include_router(router.router)

    async def http_read():
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            return await client.get("/api/performance/price?timeframe=4h")

    http_task = asyncio.create_task(http_read())
    ws_task = asyncio.create_task(stream._build_trading_view("market", "4h"))
    await asyncio.wait_for(started.wait(), timeout=2.0)
    await asyncio.sleep(0.05)
    release.set()
    response, view = await asyncio.wait_for(asyncio.gather(http_task, ws_task), timeout=2.0)

    assert response.status_code == 200
    assert len(exchange.calls) == 1
    assert response.json()["candles"] == view["price_chart"]["candles"]


async def test_price_chart_unexpected_exception_preserves_payload_and_caches_for_ten_seconds(tmp_path, monkeypatch):
    clock = use_clock(monkeypatch)
    exchange = FakeExchange(lambda *_args: candle())
    router, _state, _config = chart_router(tmp_path, exchange)
    calls = 0

    async def fail(_symbol, _frame):
        nonlocal calls
        calls += 1
        raise RuntimeError("unexpected loader failure")

    monkeypatch.setattr(router, "_load_candles", fail)
    first = await router.get_price_chart("4h")
    assert first == {
        "pair": "BTC/USDC",
        "timeframe": "4h",
        "timeframes": ["1h", "4h", "1d"],
        "days": 90,
        "available": False,
        "reason": "Market data unavailable",
        "candles": [],
        "trades": [],
    }
    clock[0] += 9.999
    assert await router.get_price_chart("4h") == first
    assert calls == 1
    clock[0] += 0.002
    assert await router.get_price_chart("4h") == first
    assert calls == 2


async def test_shared_price_load_survives_caller_cancellation(tmp_path):
    started = asyncio.Event()
    release = asyncio.Event()

    async def fetch(_symbol, _timeframe, _limit):
        started.set()
        await release.wait()
        return candle()

    exchange = FakeExchange(fetch)
    router, _state, _config = chart_router(tmp_path, exchange)
    first = asyncio.create_task(router.get_price_chart("4h"))
    second = asyncio.create_task(router.get_price_chart("4h"))
    await asyncio.wait_for(started.wait(), timeout=2.0)
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    assert not second.done()
    release.set()
    result = await asyncio.wait_for(second, timeout=2.0)
    assert result["available"] is True
    assert len(exchange.calls) == 1
    await router.get_price_chart("4h")
    assert len(exchange.calls) == 1


async def test_shared_price_load_completes_and_caches_when_only_caller_disconnects(tmp_path):
    started = asyncio.Event()
    release = asyncio.Event()

    async def fetch(_symbol, _timeframe, _limit):
        started.set()
        await release.wait()
        return candle()

    exchange = FakeExchange(fetch)
    router, _state, _config = chart_router(tmp_path, exchange)
    caller = asyncio.create_task(router.get_price_chart("4h"))
    await asyncio.wait_for(started.wait(), timeout=2.0)
    caller.cancel()
    with pytest.raises(asyncio.CancelledError):
        await caller
    release.set()
    for _ in range(3):
        await asyncio.sleep(0)
    cached = await router.get_price_chart("4h")
    assert cached["available"] is True
    assert len(exchange.calls) == 1


class FakeRag:
    def __init__(self, snapshot: Callable[[], object]) -> None:
        self.snapshot = snapshot
        self.calls = 0

    def get_news_cache_snapshot(self):
        self.calls += 1
        result = self.snapshot()
        if isinstance(result, BaseException):
            raise result
        return result


def news_router(tmp_path, rag):
    state = DashboardState()
    config = SimpleNamespace(DATA_DIR=str(tmp_path))
    return MonitorRouter(config, MagicMock(), state, None, rag, None), state


async def test_news_concurrent_reads_share_snapshot_and_cache_empty_for_ten_seconds(tmp_path, monkeypatch):
    clock = use_clock(monkeypatch)
    articles = [{"title": "x", "body": "y"}]
    rag = FakeRag(list)
    router, _state = news_router(tmp_path, rag)

    results = await asyncio.gather(*(router.get_news(preview=index % 2 == 0) for index in range(10)))
    assert all(result == {"articles": [], "count": 0} for result in results)
    assert rag.calls == 1
    await router.get_news(preview=True)
    assert rag.calls == 1

    clock[0] += 10.001
    rag.snapshot = lambda: articles
    preview = await router.get_news(preview=True)
    assert preview == {"articles": [{"title": "x", "body": "y"}], "count": 1}
    assert rag.calls == 2
    clock[0] += 3599.999
    await router.get_news(preview=False)
    assert rag.calls == 2
    clock[0] += 0.002
    await router.get_news(preview=False)
    assert rag.calls == 3


async def test_news_error_preserves_empty_payload_and_is_cached_for_ten_seconds(tmp_path, monkeypatch):
    clock = use_clock(monkeypatch)
    rag = FakeRag(lambda: RuntimeError("snapshot failed"))
    router, _state = news_router(tmp_path, rag)

    first = await router.get_news(preview=True)
    assert first == {"articles": [], "count": 0}
    clock[0] += 9.999
    assert await router.get_news(preview=False) == {"articles": [], "count": 0}
    assert rag.calls == 1
    clock[0] += 0.002
    await router.get_news(preview=False)
    assert rag.calls == 2
