from __future__ import annotations

import asyncio
from dataclasses import fields, replace
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from src.analyzer.analysis_context import AnalysisContext
from src.analyzer.analysis_engine import AnalysisEngine
from src.managers.market_data_snapshot import (
    MarketDataSlot,
    MarketDataSnapshot,
    MarketDataSnapshotCache,
)
from tests.conftest import make_config
from tests.domain_infra.test_app_runtime import trading_check_bot


def make_slot() -> MarketDataSlot:
    return MarketDataSlot.for_time(
        "binance", "BTC/USDC", "4h", datetime(2026, 1, 1, 4, 0, 5, tzinfo=UTC)
    )


def make_snapshot(slot: MarketDataSlot | None = None, ticker_price: float = 80000.0) -> MarketDataSnapshot:
    slot = slot or make_slot()
    return MarketDataSnapshot(
        slot=slot,
        ohlcv_candles=np.array([[1.0, 2.0, 0.5, 1.5], [2.0, 3.0, 1.5, 2.5]]),
        current_price=2.5,
        timestamps=[datetime(2026, 1, 1, tzinfo=UTC), datetime(2026, 1, 1, 4, tzinfo=UTC)],
        long_term_data={"data": np.array([[1.0, 2.0]]), "is_new_token": False},
        weekly_ohlcv=np.array([[1.0, 2.0]]),
        sentiment={"fear_greed_index": 50, "historical": [{"value": 50}]},
        market_overview={"total_market_cap": 1.0},
        microstructure={
            "ticker": {"last": ticker_price},
            "order_book": {
                "timestamp": 1000,
                "spread": 1.0,
                "spread_percent": 0.01,
                "bid_depth": 5.0,
                "ask_depth": 4.0,
                "imbalance": 0.1,
                "best_bid_size": 1.0,
                "best_ask_size": 2.0,
                "depth_by_level": {},
                "liquidity_near_mid": {},
            },
            "available_data": ["order_book"],
        },
        coin_details={"coin_name": "Bitcoin"},
        current_ticker={"last": ticker_price},
        rag_context="shared news",
        article_urls={"Shared": "https://example.com/shared"},
        rag_query="BTC/USDC query",
    )


def test_slot_for_time_aligns_to_timeframe_boundaries() -> None:
    before = MarketDataSlot.for_time(
        "binance", "BTC/USDC", "4h", datetime(2026, 1, 1, 3, 59, 59, tzinfo=UTC)
    )
    after = MarketDataSlot.for_time(
        "binance", "BTC/USDC", "4h", datetime(2026, 1, 1, 4, 0, 1, tzinfo=UTC)
    )
    assert before.slot_ms != after.slot_ms
    assert after.slot_ms == int(datetime(2026, 1, 1, 4, 0, tzinfo=UTC).timestamp() * 1000)
    assert after.slot_ms - before.slot_ms == 4 * 60 * 60 * 1000


def test_slot_for_time_aligns_weekly_candle_to_monday_utc() -> None:
    monday = int(datetime(2026, 1, 5, 0, 0, 0, tzinfo=UTC).timestamp() * 1000)
    week_ms = 7 * 24 * 60 * 60 * 1000
    sunday_before = MarketDataSlot.for_time(
        "binance", "BTC/USDC", "1w", datetime(2026, 1, 4, 23, 59, 59, tzinfo=UTC)
    )
    monday_start = MarketDataSlot.for_time(
        "binance", "BTC/USDC", "1w", datetime(2026, 1, 5, 0, 0, 0, tzinfo=UTC)
    )
    thursday_midweek = MarketDataSlot.for_time(
        "binance", "BTC/USDC", "1w", datetime(2026, 1, 8, 0, 0, 1, tzinfo=UTC)
    )
    next_monday = MarketDataSlot.for_time(
        "binance", "BTC/USDC", "1w", datetime(2026, 1, 12, 0, 0, 0, tzinfo=UTC)
    )
    assert sunday_before.slot_ms == monday - week_ms
    assert monday_start.slot_ms == monday
    assert thursday_midweek.slot_ms == monday
    assert next_monday.slot_ms == monday + week_ms


def test_slot_key_distinguishes_exchange_pair_and_timeframe_but_not_profile() -> None:
    base = make_slot()
    same = MarketDataSlot.for_time(
        "binance", "BTC/USDC", "4h", datetime(2026, 1, 1, 4, 0, 5, tzinfo=UTC)
    )
    assert base == same
    assert base != MarketDataSlot.for_time(
        "kucoin", "BTC/USDC", "4h", datetime(2026, 1, 1, 4, 0, 5, tzinfo=UTC)
    )
    assert base != MarketDataSlot.for_time(
        "binance", "ETH/USDC", "4h", datetime(2026, 1, 1, 4, 0, 5, tzinfo=UTC)
    )
    assert base != MarketDataSlot.for_time(
        "binance", "BTC/USDC", "1h", datetime(2026, 1, 1, 4, 0, 5, tzinfo=UTC)
    )


async def test_cache_shares_one_load_and_isolates_copies_between_consumers() -> None:
    cache = MarketDataSnapshotCache()
    slot = make_slot()
    calls = 0

    async def loader() -> MarketDataSnapshot:
        nonlocal calls
        calls += 1
        await asyncio.sleep(0)
        return make_snapshot(slot)

    first, second = await asyncio.gather(
        cache.get(slot, loader), cache.get(slot, loader)
    )
    assert calls == 1
    assert first is not second
    assert first.ohlcv_candles is not second.ohlcv_candles
    assert first.long_term_data is not second.long_term_data
    assert first.market_overview is not second.market_overview
    assert first.article_urls is not second.article_urls
    first.ohlcv_candles[0, 0] = 999.0
    first.long_term_data["data"][0, 0] = 999.0
    first.market_overview["total_market_cap"] = 999.0
    first.article_urls["Shared"] = "changed"
    first.microstructure["order_book"]["spread"] = 999.0
    assert second.ohlcv_candles[0, 0] == 1.0
    assert second.long_term_data["data"][0, 0] == 1.0
    assert second.market_overview["total_market_cap"] == 1.0
    assert second.article_urls["Shared"] == "https://example.com/shared"
    assert second.microstructure["order_book"]["spread"] == 1.0
    third = await cache.get(slot, loader)
    assert calls == 1
    assert third.ohlcv_candles[0, 0] == 1.0
    assert third.article_urls["Shared"] == "https://example.com/shared"


async def test_cache_does_not_share_across_different_market_keys() -> None:
    cache = MarketDataSnapshotCache()
    base = make_slot()
    other = MarketDataSlot.for_time(
        "kucoin", "BTC/USDC", "4h", datetime(2026, 1, 1, 4, 0, 5, tzinfo=UTC)
    )
    calls = 0

    async def loader() -> MarketDataSnapshot:
        nonlocal calls
        calls += 1
        return make_snapshot(base)

    await cache.get(base, loader)
    await cache.get(other, loader)
    assert calls == 2


async def test_failed_load_is_not_cached_and_next_call_retries() -> None:
    cache = MarketDataSnapshotCache()
    slot = make_slot()
    attempts = 0

    async def failing() -> MarketDataSnapshot:
        nonlocal attempts
        attempts += 1
        await asyncio.sleep(0)
        raise RuntimeError("exchange down")

    results = await asyncio.gather(
        cache.get(slot, failing), cache.get(slot, failing), return_exceptions=True
    )
    assert attempts == 1
    assert all(isinstance(item, RuntimeError) for item in results)

    async def succeeding() -> MarketDataSnapshot:
        nonlocal attempts
        attempts += 1
        return make_snapshot(slot)

    recovered = await cache.get(slot, succeeding)
    assert attempts == 2
    assert recovered.slot == slot


async def test_cancelling_one_waiter_does_not_cancel_shared_load() -> None:
    cache = MarketDataSnapshotCache()
    slot = make_slot()
    release = asyncio.Event()
    calls = 0

    async def loader() -> MarketDataSnapshot:
        nonlocal calls
        calls += 1
        await release.wait()
        return make_snapshot(slot)

    first = asyncio.create_task(cache.get(slot, loader))
    second = asyncio.create_task(cache.get(slot, loader))
    await asyncio.sleep(0)
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    release.set()
    snapshot = await second
    assert calls == 1
    assert snapshot.current_price == 2.5
    assert first.cancelled()


async def test_new_slot_replaces_old_slot_in_cache() -> None:
    cache = MarketDataSnapshotCache()
    old_slot = make_slot()
    new_slot = MarketDataSlot.for_time(
        "binance", "BTC/USDC", "4h", datetime(2026, 1, 1, 8, 0, 5, tzinfo=UTC)
    )
    calls = 0

    async def loader() -> MarketDataSnapshot:
        nonlocal calls
        calls += 1
        return make_snapshot(old_slot)

    await cache.get(old_slot, loader)
    await cache.get(new_slot, loader)
    assert calls == 2
    await cache.get(new_slot, loader)
    assert calls == 2


async def test_completed_snapshot_reuse_is_limited_to_30_seconds_monotonic() -> None:
    now = [1000.0]
    cache = MarketDataSnapshotCache(clock=lambda: now[0])
    slot = make_slot()
    calls = 0

    async def loader() -> MarketDataSnapshot:
        nonlocal calls
        calls += 1
        return make_snapshot(slot)

    first = await cache.get(slot, loader)
    assert calls == 1
    now[0] += 29.9
    second = await cache.get(slot, loader)
    assert calls == 1
    assert second is not first
    now[0] += 0.1
    third = await cache.get(slot, loader)
    assert calls == 2
    assert third is not first


async def test_completed_snapshot_is_retried_after_60_seconds_in_same_slot_without_sleep() -> None:
    now = [1000.0]
    cache = MarketDataSnapshotCache(clock=lambda: now[0])
    slot = make_slot()
    calls = 0

    async def loader() -> MarketDataSnapshot:
        nonlocal calls
        calls += 1
        await asyncio.sleep(0)
        return make_snapshot(slot)

    first = await cache.get(slot, loader)
    assert calls == 1
    now[0] += 60.0
    second = await cache.get(slot, loader)
    assert calls == 2
    assert second is not first
    assert second.slot == slot


async def test_single_flight_still_joins_in_flight_load_after_ttl_passes() -> None:
    now = [1000.0]
    cache = MarketDataSnapshotCache(clock=lambda: now[0])
    slot = make_slot()
    release = asyncio.Event()
    calls = 0

    async def loader() -> MarketDataSnapshot:
        nonlocal calls
        calls += 1
        await release.wait()
        return make_snapshot(slot)

    first = asyncio.create_task(cache.get(slot, loader))
    second = asyncio.create_task(cache.get(slot, loader))
    await asyncio.sleep(0)
    now[0] += 60.0
    release.set()
    first_result, second_result = await asyncio.gather(first, second)
    assert calls == 1
    assert first_result is not second_result
    assert first_result.ohlcv_candles is not second_result.ohlcv_candles


def engine_for_test(
    collector: MagicMock,
    rag: MagicMock,
    builder: MagicMock,
) -> AnalysisEngine:
    config = make_config(TIMEFRAME="4h")
    engine = AnalysisEngine(
        MagicMock(), rag, MagicMock(), MagicMock(), config,
        prompt_builder=builder, data_collector=collector,
    )
    engine.symbol = "BTC/USDC"
    engine.base_symbol = "BTC"
    engine.context = AnalysisContext("BTC/USDC")
    engine.context.exchange = "binance"
    engine.context.timeframe = "4h"
    engine.timeframe = "4h"
    return engine


async def test_two_profiles_share_one_analyzer_load_and_keep_context_and_brain_separate() -> None:
    slot = make_slot()
    rag = MagicMock()
    rag.config = MagicMock(RAG_NEWS_LIMIT=5)
    rag.build_context_query.return_value = "BTC/USDC query"
    rag.retrieve_context = AsyncMock(return_value="shared news")
    rag.get_latest_article_urls_snapshot.return_value = {"Shared": "https://example.com/shared"}
    collector_calls = 0
    enrich_calls = 0

    async def collect(context: AnalysisContext) -> dict:
        nonlocal collector_calls
        collector_calls += 1
        context.ohlcv_candles = np.array([[1.0, 2.0, 0.5, 1.5], [2.0, 3.0, 1.5, 2.5]])
        context.current_price = 2.5
        context.timestamps = [datetime(2026, 1, 1, tzinfo=UTC), datetime(2026, 1, 1, 4, tzinfo=UTC)]
        context.long_term_data = {"data": np.array([[1.0, 2.0]])}
        context.weekly_ohlcv = np.array([[1.0, 2.0]])
        context.sentiment = {"fear_greed_index": 50}
        return {"success": True, "errors": [], "article_urls": {}}

    async def enrichment(current_ticker=None):
        nonlocal enrich_calls
        enrich_calls += 1
        return (
            {"total_market_cap": 1.0},
            make_snapshot(slot).microstructure,
            {"coin_name": "Bitcoin"},
        )

    first_collector = MagicMock()
    first_collector.collect_data = AsyncMock(side_effect=collect)
    second_collector = MagicMock()
    second_collector.collect_data = AsyncMock(side_effect=collect)
    first_builder = MagicMock()
    first_builder.custom_instructions = []
    first_builder.add_custom_instruction = MagicMock(
        side_effect=lambda text: first_builder.custom_instructions.append(text)
    )
    second_builder = MagicMock()
    second_builder.custom_instructions = []
    second_builder.add_custom_instruction = MagicMock(
        side_effect=lambda text: second_builder.custom_instructions.append(text)
    )
    first_engine = engine_for_test(first_collector, rag, first_builder)
    second_engine = engine_for_test(second_collector, rag, second_builder)
    first_engine._fetch_market_enrichment = AsyncMock(side_effect=enrichment)
    second_engine._fetch_market_enrichment = AsyncMock(side_effect=enrichment)
    first_engine._render_chart_for_humans = AsyncMock()
    second_engine._render_chart_for_humans = AsyncMock()
    seen_brains: list[tuple[str, object]] = []
    generated: list[str] = []
    captured_instructions: list[tuple[str, list[str]]] = []

    for name, engine in (("first", first_engine), ("second", second_engine)):
        async def technical(engine=engine):
            engine.context.technical_data = {"rsi": 50}

        async def brain_context(brain_service, technical_data, name=name):
            seen_brains.append((name, brain_service))
            return f"brain-{name}"

        async def generate(*args, name=name, builder=(first_builder if name == "first" else second_builder), **kwargs):
            generated.append(name)
            captured_instructions.append((name, list(builder.custom_instructions)))
            return {"analysis": {"signal": "HOLD"}}

        engine._perform_technical_analysis = technical
        engine._generate_brain_context_from_current_indicators = brain_context
        engine._generate_ai_analysis = generate
        engine.previous_microstructure_snapshots = {}

    cache = MarketDataSnapshotCache()
    first_snapshot = await cache.get(
        slot, lambda: first_engine.load_market_data_snapshot(slot, {"last": 80000.0})
    )
    second_snapshot = await cache.get(
        slot, lambda: second_engine.load_market_data_snapshot(slot, {"last": 80000.0})
    )
    assert first_snapshot is not second_snapshot

    brain_one = MagicMock(name="brain-one")
    brain_two = MagicMock(name="brain-two")
    result_one = await first_engine.analyze_market(
        brain_service=brain_one, current_ticker={"last": 80000.0}, market_data_snapshot=first_snapshot
    )
    result_two = await second_engine.analyze_market(
        brain_service=brain_two, current_ticker={"last": 80000.0}, market_data_snapshot=second_snapshot
    )
    assert result_one == {"analysis": {"signal": "HOLD"}}
    assert result_two == {"analysis": {"signal": "HOLD"}}
    assert collector_calls == 1
    assert second_collector.collect_data.await_count == 0
    assert enrich_calls == 1
    assert rag.retrieve_context.await_count == 1
    assert generated == ["first", "second"]
    assert seen_brains == [("first", brain_one), ("second", brain_two)]
    assert captured_instructions == [("first", ["shared news"]), ("second", ["shared news"])]
    assert first_builder.custom_instructions == []
    assert second_builder.custom_instructions == []
    assert first_engine.context.ohlcv_candles is not second_engine.context.ohlcv_candles
    assert first_engine.context.market_microstructure is not second_engine.context.market_microstructure
    first_engine.context.ohlcv_candles[0, 0] = 999.0
    first_engine.context.market_microstructure["order_book"]["spread"] = 999.0
    assert second_engine.context.ohlcv_candles[0, 0] == 1.0
    assert second_engine.context.market_microstructure["order_book"]["spread"] == 1.0
    assert "brain" not in {field.name for field in fields(MarketDataSnapshot)}


async def test_app_uses_shared_snapshot_for_analysis_but_own_ticker_for_monitoring() -> None:
    cache = MarketDataSnapshotCache()
    harness = trading_check_bot(market_data_cache=cache)
    harness.bot.current_exchange_id = "binance"
    slot = MarketDataSlot.for_time("binance", "BTC/USDC", "4h")
    snapshot = make_snapshot(slot, ticker_price=80000.0)
    harness.market_analyzer.load_market_data_snapshot = AsyncMock(return_value=snapshot)

    await harness.bot._execute_trading_check(1, force_news_update=False, is_candle_close=False)

    harness.bot._build_analysis_context.assert_awaited_once_with(80000.0, {"last": 80000.0})
    harness.position_monitor.check_soft_exit_status.assert_awaited_once_with(
        77163.94, is_candle_close=False
    )
    kwargs = harness.market_analyzer.analyze_market.await_args.kwargs
    passed = kwargs["market_data_snapshot"]
    assert passed is not snapshot
    assert passed.current_ticker == {"last": 80000.0}
    assert passed.rag_context == "shared news"
    harness.market_analyzer.load_market_data_snapshot.assert_awaited_once_with(
        slot, {"last": 77163.94}
    )


async def test_app_without_cache_keeps_local_ticker_and_no_snapshot_argument() -> None:
    harness = trading_check_bot()
    harness.bot.current_exchange_id = "binance"

    await harness.bot._execute_trading_check(1, force_news_update=False, is_candle_close=False)

    harness.bot._build_analysis_context.assert_awaited_once_with(
        77163.94, {"last": 77163.94}
    )
    kwargs = harness.market_analyzer.analyze_market.await_args.kwargs
    assert "market_data_snapshot" not in kwargs


async def test_failed_rag_load_does_not_break_shared_snapshot() -> None:
    slot = make_slot()
    rag = MagicMock()
    rag.config = MagicMock(RAG_NEWS_LIMIT=5)
    rag.build_context_query.return_value = "query"
    rag.retrieve_context = AsyncMock(side_effect=RuntimeError("rag down"))

    async def collect(context: AnalysisContext) -> dict:
        context.ohlcv_candles = np.array([[1.0, 2.0, 0.5, 1.5], [2.0, 3.0, 1.5, 2.5]])
        context.current_price = 2.5
        context.timestamps = [datetime(2026, 1, 1, tzinfo=UTC)]
        return {"success": True, "errors": [], "article_urls": {}}

    collector = MagicMock()
    collector.collect_data = AsyncMock(side_effect=collect)
    builder = MagicMock()
    builder.custom_instructions = []
    engine = engine_for_test(collector, rag, builder)
    engine._fetch_market_enrichment = AsyncMock(
        return_value=({}, make_snapshot(slot).microstructure, {})
    )
    snapshot = await engine.load_market_data_snapshot(slot, {"last": 80000.0})
    assert snapshot.rag_context is None
    assert snapshot.article_urls == {}
    assert snapshot.ohlcv_candles[0, 0] == 1.0


@pytest.mark.parametrize("snapshot_ticker", [None, {"last": None}, {"last": "bad"}])
async def test_app_keeps_local_ticker_when_snapshot_has_no_valid_price(snapshot_ticker) -> None:
    cache = MarketDataSnapshotCache()
    harness = trading_check_bot(market_data_cache=cache)
    harness.bot.current_exchange_id = "binance"
    slot = MarketDataSlot.for_time("binance", "BTC/USDC", "4h")
    snapshot = replace(make_snapshot(slot, ticker_price=80000.0), current_ticker=snapshot_ticker)
    harness.market_analyzer.load_market_data_snapshot = AsyncMock(return_value=snapshot)

    await harness.bot._execute_trading_check(1, force_news_update=False, is_candle_close=False)

    harness.bot._build_analysis_context.assert_awaited_once_with(
        77163.94, {"last": 77163.94}
    )
    assert "market_data_snapshot" in harness.market_analyzer.analyze_market.await_args.kwargs


async def test_malformed_microstructure_does_not_keep_previous_cycle_data() -> None:
    engine = engine_for_test(MagicMock(), MagicMock(), MagicMock())
    engine.context.market_overview = {"old": True}
    engine.context.market_microstructure = {"order_book": {"spread": 1.0}}
    engine.context.coin_details = {"old": True}
    bad_microstructure = {"order_book": {"spread": "bad"}, "timestamp": 1}
    engine._fetch_market_enrichment = AsyncMock(
        return_value=({"new": True}, bad_microstructure, {"coin": "new"})
    )

    await engine._enrich_market_context()

    assert engine.context.market_microstructure == {}
    assert engine.context.market_overview == {"new": True}
    assert engine.context.coin_details == {"coin": "new"}

    engine.context.market_overview = {"old": True}
    engine.context.market_microstructure = {"order_book": {"spread": 1.0}}
    engine.context.coin_details = {"old": True}
    engine._fetch_market_enrichment = AsyncMock(return_value=({}, {}, {}))
    snapshot = replace(make_snapshot(make_slot()), microstructure=bad_microstructure)

    await engine._enrich_market_context(market_data_snapshot=snapshot)

    assert engine.context.market_microstructure == {}
    assert engine.context.market_overview == snapshot.market_overview
    assert engine.context.coin_details == snapshot.coin_details
    assert engine._fetch_market_enrichment.await_count == 0
