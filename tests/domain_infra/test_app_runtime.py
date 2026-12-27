

import asyncio
import io
import json
import logging
import os
import signal
import sys
import tempfile
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, call, patch
from zoneinfo import ZoneInfo

import numpy as np
import pytest
from rich.console import Console

from src.analyzer.analysis_context import AnalysisContext
from src.analyzer.formatters.ev_formatter import EVFrameworkFormatter
from src.app import BotServices, CryptoTradingBot
from src.logger.logger import Logger
from src.managers.cycle_metrics import append_cycle, load_cycles
from src.managers.persistence_manager import PersistenceManager
from src.platforms.binance_trade_stream import MarketPrint
from src.trading.cycle_state import hash_decision
from src.trading.data_models import TradeDecision
from src.trading.executor_handler import ExecutorHandler
from src.trading.executor_reconciliation import PositionIntentLedger
from src.trading.lifecycle import INTENT_ACTION_ENTRY, INTENT_PENDING, CycleState
from src.utils.format_utils import FormatUtils
from src.utils.graceful_shutdown_manager import GracefulShutdownManager
from src.utils.keyboard_handler import KeyboardHandler
from src.utils.time_utils import day_stamp
from src.utils.timeframe_validator import TimeframeValidator
from tests.conftest import make_config, null_logger


class NaiveUtcDateTime(datetime):
    def astimezone(self, tz=None):
        raise AssertionError("naive UTC timestamps must not be reinterpreted as local time")


@pytest.fixture(autouse=True)
def instant_shutdown_settle(monkeypatch):
    monkeypatch.setattr(GracefulShutdownManager, "SHUTDOWN_SETTLE_SECONDS", 0.0)


def shutdown_manager() -> GracefulShutdownManager:

    return GracefulShutdownManager(loop=asyncio.new_event_loop(), logger=MagicMock())


@pytest.mark.parametrize(
    ("reload_requested", "client_created", "earlier_cleanup_fails"),
    [
        pytest.param(False, False, False, id="plain-shutdown"),
        pytest.param(True, True, False, id="reload-with-client"),
        pytest.param(False, True, True, id="client-and-cleanup-failure"),
        pytest.param(True, False, True, id="reload-and-cleanup-failure"),
    ],
)
async def test_initialize_wires_executor_cleanup_into_real_shutdown(reload_requested, client_created, earlier_cleanup_fails):
    loop = MagicMock()
    loop.shutdown_asyncgens = AsyncMock()
    manager = GracefulShutdownManager(loop=loop, logger=MagicMock())
    handler = ExecutorHandler(MagicMock(), SimpleNamespace(DATA_DIR="data"), MagicMock())
    client = handler._get_client() if client_created else None
    close = AsyncMock(wraps=handler.close)
    handler.close = close
    keyboard = MagicMock()
    keyboard.start_listening = AsyncMock()
    keyboard.stop_listening = AsyncMock()
    bot = trading_check_bot(shutdown_manager=manager, executor_handler=handler,
                            keyboard_handler=keyboard, discord_notifier=None).bot
    if earlier_cleanup_fails:
        bot.model_manager.close = AsyncMock(side_effect=RuntimeError("Earlier provider cleanup failed"))
    try:
        await bot.initialize()
        if reload_requested:
            assert manager.request_reload() is True
        await manager.shutdown_gracefully()
        await manager.shutdown_gracefully()
        close.assert_awaited_once_with()
        assert handler._http_client is None
        if client is not None:
            assert client.is_closed
        assert bot.running is False
    finally:
        await handler.close()


async def test_shutdown_abandons_a_hanging_callback_and_runs_the_rest():
    loop = MagicMock()
    loop.shutdown_asyncgens = AsyncMock()
    manager = GracefulShutdownManager(loop=loop, logger=MagicMock())
    manager.CALLBACK_TIMEOUT_SECONDS = 0.05
    ran: list[str] = []

    async def hangs():
        await asyncio.sleep(3600)

    async def after_hang():
        ran.append("after")

    manager.register_shutdown_callback(hangs)
    manager.register_shutdown_callback(after_hang)

    await asyncio.wait_for(manager.shutdown_gracefully(), timeout=5.0)

    assert ran == ["after"]
    assert manager.logger.error.called


async def test_signal_shutdown_is_awaited_and_never_asks_for_confirmation():
    manager = GracefulShutdownManager(loop=asyncio.get_running_loop(), logger=MagicMock())
    assert await manager.wait_for_shutdown(0.01) is True

    release = asyncio.Event()
    finished: list[str] = []

    async def waits():
        await release.wait()
        finished.append("done")

    manager.register_shutdown_callback(waits)
    manager.handle_signal(signal.SIGTERM)
    await asyncio.sleep(0)

    assert await manager.wait_for_shutdown(0.05) is False
    assert finished == []

    release.set()
    assert await manager.wait_for_shutdown(5.0) is True
    assert finished == ["done"]


def wait_bot() -> CryptoTradingBot:
    services = MagicMock()
    services.logger = MagicMock()
    services.config = MagicMock()
    services.dashboard_state = None
    services.discord_notifier = None
    services.shutdown_manager = None
    for name in (
        "exchange_manager",
        "market_analyzer",
        "trading_strategy",
        "keyboard_handler",
        "rag_engine",
        "persistence",
        "model_manager",
        "brain_service",
        "statistics_service",
        "memory_service",
        "exit_monitor",
    ):
        setattr(services, name, MagicMock())
    for name in ("coingecko_api", "market_api", "alternative_me_api", "http_session", "executor_handler",
                 "position_monitor_factory", "force_analysis_event", "discord_task"):
        setattr(services, name, None)

    bot = CryptoTradingBot(services)
    bot.current_timeframe = "15m"
    bot._interruptible_sleep = AsyncMock(return_value=False)
    return bot


def trading_check_bot(**overrides: Any) -> SimpleNamespace:

    config = SimpleNamespace(
        MAIN_CHANNEL_ID=123,
        RAG_UPDATE_TIMEOUT=1,
        EXECUTOR_API_ENABLED=False,
        EXECUTOR_API_URL="http://127.0.0.1:9199/decision",
        RESEARCH_TEAM_ENABLED=False,
        MIN_RR_ENTRY=1.0,
        EXECUTOR_MAX_POSITION_USDC=0.0,
        DEMO_QUOTE_CAPITAL=10000.0,
        EXECUTOR_VERDICT_PATH="data/trading/executor_verdicts.jsonl",
    )
    discord_notifier = MagicMock()
    discord_notifier.send_analysis_notification = AsyncMock()
    market_analyzer = MagicMock()
    market_analyzer.context = None
    market_analyzer.analyze_market = AsyncMock(
        return_value={
            "analysis": {"signal": "SELL", "confidence": 82, "reasoning": "Bearish structure confirmed."},
            "raw_response": 'AI reasoning text {"analysis": {}}',
        }
    )
    market_analyzer.last_chart_buffer = None
    persistence = MagicMock()
    persistence.data_dir = Path(tempfile.mkdtemp(prefix="llm_trader_bot_state_"))
    persistence.async_save_last_analysis_time = AsyncMock()
    persistence.get_last_analysis_time = MagicMock(return_value=datetime.now(timezone.utc))
    persistence.async_load_previous_response = AsyncMock(return_value={})
    trading_strategy = MagicMock()
    trading_strategy.position_intents = MagicMock(
        return_value=PositionIntentLedger(persistence.data_dir / "bot_position_intents.jsonl")
    )
    trading_strategy.process_analysis = AsyncMock(return_value=SimpleNamespace(action="SELL"))
    trading_strategy.current_position = object()
    trading_strategy.position_snapshot_token = MagicMock(return_value="flat")
    trading_strategy.protection_snapshot = MagicMock(return_value=None)
    trading_strategy.protection_loosening_reason = MagicMock(return_value=None)
    trading_strategy.take_executor_side_exit_reason = MagicMock(return_value=None)
    trading_strategy.take_paper_analysis_exit_reason = MagicMock(return_value=None)
    trading_strategy.take_state_divergence = MagicMock(return_value=None)
    trading_strategy.take_unconfirmed_intent_alert = MagicMock(return_value=None)
    trading_strategy.take_rejected_intent_alert = MagicMock(return_value=None)
    trading_strategy.take_pending_local_close_decision = MagicMock(return_value=None)
    trading_strategy.resolve_position_intents_after_forward = AsyncMock(return_value=None)
    trading_strategy.reconcile_local_position = AsyncMock(return_value=None)
    trading_strategy.get_position_context = MagicMock(return_value="position context")
    memory_service = MagicMock()
    statistics_service = MagicMock()
    statistics_service.get_context = MagicMock(return_value="stats")
    brain_service = MagicMock()
    brain_service.get_dynamic_thresholds = MagicMock(return_value={})
    position_monitor = MagicMock()
    position_monitor.check_soft_exit_status = AsyncMock()
    position_monitor.handle_new_position = AsyncMock()

    services: dict[str, Any] = {
        "logger": MagicMock(),
        "config": config,
        "shutdown_manager": None,
        "exchange_manager": MagicMock(),
        "market_analyzer": market_analyzer,
        "trading_strategy": trading_strategy,
        "discord_notifier": discord_notifier,
        "keyboard_handler": MagicMock(),
        "rag_engine": MagicMock(),
        "coingecko_api": MagicMock(),
        "market_api": MagicMock(),
        "alternative_me_api": MagicMock(),
        "http_session": MagicMock(),
        "persistence": persistence,
        "model_manager": MagicMock(),
        "brain_service": brain_service,
        "statistics_service": statistics_service,
        "memory_service": memory_service,
        "exit_monitor": MagicMock(),
        "dashboard_state": None,
        "discord_task": None,
        "position_monitor_factory": lambda _bot: position_monitor,
    }
    services.update(overrides)

    bot = CryptoTradingBot(BotServices(**services))
    bot.current_symbol = "BTC/USDC"
    bot.current_timeframe = "4h"
    bot._fetch_ticker_data = AsyncMock(return_value=({"last": 77163.94}, 77163.94))
    bot._execute_market_knowledge_update = AsyncMock()
    bot._build_analysis_context = AsyncMock(return_value={})
    bot._save_analysis_data = AsyncMock()
    return SimpleNamespace(
        bot=bot,
        discord_notifier=discord_notifier,
        market_analyzer=market_analyzer,
        position_monitor=position_monitor,
        trading_strategy=trading_strategy,
    )


async def test_exchange_side_exit_reports_through_the_position_monitor() -> None:

    harness = trading_check_bot()
    harness.position_monitor.handle_position_closed = AsyncMock()
    harness.trading_strategy.take_executor_side_exit_reason = MagicMock(
        return_value="Executor confirmed flat — stop_loss_filled @ 78800.0"
    )

    await harness.bot._report_executor_side_exit()

    harness.position_monitor.handle_position_closed.assert_awaited_once_with(
        "Executor confirmed flat — stop_loss_filled @ 78800.0"
    )


async def test_no_closing_summary_without_a_booked_exchange_exit() -> None:

    harness = trading_check_bot()
    harness.position_monitor.handle_position_closed = AsyncMock()

    harness.trading_strategy.take_executor_side_exit_reason = MagicMock(return_value=None)
    await harness.bot._report_executor_side_exit()
    harness.position_monitor.handle_position_closed.assert_not_awaited()


async def test_state_divergence_is_alerted_to_the_operator() -> None:

    harness = trading_check_bot()
    harness.discord_notifier.send_message = AsyncMock()
    harness.trading_strategy.take_state_divergence = MagicMock(
        return_value="executor reports no open position for BTC/USDC, but has no exit record"
    )

    await harness.bot._report_state_divergence()

    calls = harness.discord_notifier.send_message.await_args_list
    assert len(calls) == 1
    assert "no exit record" in calls[0].args[0]


async def test_local_exit_recommendation_is_forwarded_never_closed_locally() -> None:

    from src.trading.data_models import TradeDecision

    executor_handler = MagicMock()
    executor_handler.handle = AsyncMock(return_value=True)
    harness = trading_check_bot(executor_handler=executor_handler)
    decision = TradeDecision(
        timestamp=datetime.now(timezone.utc),
        symbol="BTC/USDC",
        action="CLOSE",
        confidence="HIGH",
        price=78000.0,
        fee=0.0,
        reasoning="the local exit condition stop_loss",
        order_id="close-1",
    )
    harness.trading_strategy.take_pending_local_close_decision = MagicMock(return_value=decision)
    harness.trading_strategy.resolve_position_intents_after_forward = AsyncMock(
        return_value="pending"
    )

    state = await harness.bot._forward_local_exit_request()

    assert state == "pending"
    executor_handler.handle.assert_awaited_once()
    assert executor_handler.handle.await_args.args == ({"signal": "CLOSE"}, decision, "BTC/USDC")
    harness.trading_strategy.resolve_position_intents_after_forward.assert_awaited_once_with(
        order_id="close-1", delivered=True
    )


async def test_local_exit_recommendation_is_queued_when_no_executor_handler_exists() -> None:

    executor_handler_missing = trading_check_bot()
    executor_handler_missing.trading_strategy.take_pending_local_close_decision = MagicMock(
        return_value=SimpleNamespace(action="CLOSE", order_id="close-1")
    )

    assert await executor_handler_missing.bot._forward_local_exit_request() is None
    executor_handler_missing.trading_strategy.take_pending_local_close_decision.assert_not_called()


async def test_the_monitor_can_forward_a_close_through_the_public_hook() -> None:

    executor_handler = MagicMock()
    executor_handler.handle = AsyncMock(return_value=True)
    harness = trading_check_bot(executor_handler=executor_handler)
    harness.trading_strategy.take_pending_local_close_decision = MagicMock(
        return_value=SimpleNamespace(action="CLOSE", order_id="close-1")
    )
    harness.trading_strategy.resolve_position_intents_after_forward = AsyncMock(
        return_value="pending"
    )

    assert await harness.bot.forward_local_exit_request() == "pending"
    executor_handler.handle.assert_awaited_once()


def test_reload_flag_lifecycle():
    manager = shutdown_manager()
    try:
        assert manager.reload_requested is False
        assert manager.request_reload() is True
        assert manager.reload_requested is True

        manager._shutting_down = True
        assert manager.request_reload() is False
    finally:
        manager.loop.close()


@pytest.mark.parametrize(
    ("launcher_supported", "manager_accepts", "expected_requests", "expected_running"),
    [(False, True, 0, True), (True, True, 1, False), (True, False, 1, True)],
    ids=["no-launcher-support", "reload-accepted", "shutdown-already-running"],
)
async def test_request_reload_command(monkeypatch, launcher_supported, manager_accepts, expected_requests, expected_running):
    if launcher_supported:
        monkeypatch.setenv("LLM_TRADER_RELOAD_SUPPORTED", "1")
    else:
        monkeypatch.delenv("LLM_TRADER_RELOAD_SUPPORTED", raising=False)

    bot = object.__new__(CryptoTradingBot)
    bot.logger = MagicMock()
    bot.running = True
    manager = MagicMock()
    manager.request_reload.return_value = manager_accepts
    bot.shutdown_manager = manager

    reason = bot.request_reload()

    assert manager.request_reload.call_count == expected_requests
    assert bot.running is expected_running
    assert (reason is None) is (not expected_running)


async def test_keyboard_commands_are_case_sensitive(monkeypatch):
    handler = KeyboardHandler(logger=None)
    hits: list[str] = []

    async def callback():
        hits.append("R")

    handler.register_command("R", callback, "Reload")
    monkeypatch.setattr(handler, "_has_input", MagicMock(side_effect=[True, False, True, False]))
    monkeypatch.setattr(handler, "_read_key", MagicMock(side_effect=["R", "r"]))

    await handler._process_keyboard_input()
    assert hits == ["R"]

    await handler._process_keyboard_input()
    assert hits == ["R"]


def test_timeframe_validator_boundaries():
    for timeframe, expected_minutes in [("5m", 5), ("15m", 15), ("30m", 30)]:
        assert TimeframeValidator.validate(timeframe) is True
        assert TimeframeValidator.is_ccxt_compatible(timeframe) is True
        assert TimeframeValidator.to_minutes(timeframe) == expected_minutes
        assert TimeframeValidator.validate_and_normalize(timeframe.upper()) == timeframe

    current_time = datetime(2026, 4, 30, 13, 43, 28, tzinfo=timezone.utc)
    for timeframe, expected_next in [
        ("5m", datetime(2026, 4, 30, 13, 45, tzinfo=timezone.utc)),
        ("15m", datetime(2026, 4, 30, 13, 45, tzinfo=timezone.utc)),
        ("30m", datetime(2026, 4, 30, 14, 0, tzinfo=timezone.utc)),
    ]:
        next_candle = TimeframeValidator.calculate_next_candle_time(
            int(current_time.timestamp() * 1000), timeframe
        )
        assert datetime.fromtimestamp(next_candle / 1000, timezone.utc) == expected_next

    with pytest.raises(ValueError, match="Unsupported timeframe"):
        TimeframeValidator.validate_and_normalize("3m")
    with pytest.raises(ValueError, match="Unrecognized timeframe"):
        TimeframeValidator.to_minutes("3m")


def test_next_candle_time_stays_on_utc_boundaries_across_dst_change():
    warsaw = ZoneInfo("Europe/Warsaw")
    before_dst = datetime(2026, 3, 29, 1, 30, tzinfo=warsaw)
    after_dst = datetime(2026, 3, 29, 6, 30, tzinfo=warsaw)

    next_before = TimeframeValidator.calculate_next_candle_time(int(before_dst.timestamp() * 1000), "4h")
    next_after = TimeframeValidator.calculate_next_candle_time(int(after_dst.timestamp() * 1000), "4h")

    assert datetime.fromtimestamp(next_before / 1000, timezone.utc) == datetime(2026, 3, 29, 4, 0, tzinfo=timezone.utc)
    assert datetime.fromtimestamp(next_after / 1000, timezone.utc) == datetime(2026, 3, 29, 8, 0, tzinfo=timezone.utc)


def test_next_candle_time_and_labels_survive_the_autumn_dst_change():
    warsaw = ZoneInfo("Europe/Warsaw")
    before_switch = datetime(2026, 10, 25, 0, 4, tzinfo=timezone.utc)
    after_switch = datetime(2026, 10, 25, 4, 4, tzinfo=timezone.utc)

    next_before = TimeframeValidator.calculate_next_candle_time(
        int(before_switch.timestamp() * 1000), "4h"
    )
    next_after = TimeframeValidator.calculate_next_candle_time(
        int(after_switch.timestamp() * 1000), "4h"
    )

    assert datetime.fromtimestamp(next_before / 1000, timezone.utc) == datetime(
        2026, 10, 25, 4, 0, tzinfo=timezone.utc
    )
    assert datetime.fromtimestamp(next_after / 1000, timezone.utc) == datetime(
        2026, 10, 25, 8, 0, tzinfo=timezone.utc
    )
    assert before_switch.astimezone(warsaw).strftime("%H:%M %Z") == "02:04 CEST"
    assert after_switch.astimezone(warsaw).strftime("%H:%M %Z") == "05:04 CET"
    assert (
        CryptoTradingBot._format_utc_and_local(
            datetime.fromtimestamp(next_before / 1000, timezone.utc), warsaw
        )
        == "2026-10-25 04:00:00 UTC / 2026-10-25 05:00:00 CET"
    )


def test_bot_formats_analysis_times_in_utc_and_local():
    bot = CryptoTradingBot.__new__(CryptoTradingBot)
    bot.persistence = MagicMock()
    bot.persistence.get_last_analysis_time.return_value = NaiveUtcDateTime(2026, 4, 14, 4, 0, 48)

    assert bot._get_formatted_last_analysis_time() == "2026-04-14 04:00:48 UTC"
    assert (
        CryptoTradingBot._format_utc_and_local(datetime(2026, 4, 14, 8, 0, tzinfo=timezone.utc), ZoneInfo("Europe/Warsaw"))
        == "2026-04-14 08:00:00 UTC / 2026-04-14 10:00:00 CEST"
    )


def test_calculate_next_check_delay_and_guard():
    bot = wait_bot()

    with patch("src.app.time.time", return_value=1_000_000.0), patch("src.app.TimeframeValidator") as validator:
        validator.calculate_next_candle_time.return_value = int((1_000_000.0 + 200) * 1000)
        delay_seconds, next_check_time = bot._calculate_next_check(int((1_000_000.0 - 100) * 1000))

    assert delay_seconds > 0
    assert type(next_check_time) is datetime
    assert next_check_time.tzinfo == timezone.utc

    with patch("src.app.TimeframeValidator") as validator:
        validator.calculate_next_candle_time.return_value = 1_747_000_000_000
        assert bot._calculate_next_check(1_746_000_000_000)[0] == 0.0

    bot.current_timeframe = None
    with pytest.raises(ValueError, match="current timeframe is not set"):
        bot._calculate_next_check(1_000_000_000_000)


async def test_wait_for_next_timeframe_logs_updates_dashboard_and_recovers():
    bot: Any = wait_bot()
    bot.dashboard_state = MagicMock()
    bot.dashboard_state.update_next_check = AsyncMock()

    with patch("src.app.TimeframeValidator") as validator:
        validator.calculate_next_candle_time.return_value = 1_750_000_000_000
        assert await bot._wait_for_next_timeframe() is False

    bot._interruptible_sleep.assert_awaited_once()
    assert "Next check" in bot.logger.info.call_args[0][0]
    bot.dashboard_state.update_next_check.assert_awaited_once()

    bot.current_timeframe = None
    bot._interruptible_sleep.reset_mock()
    with patch("src.app.ERROR_WAIT_LONG", 1):
        assert await bot._wait_for_next_timeframe() is False
    bot._interruptible_sleep.assert_awaited_with(1)


async def test_force_analysis_requested_before_sleep_wakes_the_wait_immediately():
    bot: Any = wait_bot()
    bot.running = True
    bot._force_analysis.set()

    assert await CryptoTradingBot._interruptible_sleep(bot, 30) is True
    assert not bot._force_analysis.is_set()


async def test_wait_until_next_timeframe_after_short_circuits_and_recovers():
    bot: Any = wait_bot()
    last_analysis = datetime.now(timezone.utc) - timedelta(hours=1)

    with patch("src.app.TimeframeValidator") as validator:
        validator.calculate_next_candle_time.return_value = 1
        assert await bot._wait_until_next_timeframe_after(last_analysis) is None
    bot._interruptible_sleep.assert_not_called()

    with patch("src.app.TimeframeValidator") as validator:
        validator.calculate_next_candle_time.return_value = 9_999_999_999_999_999
        validator.is_same_candle.return_value = True
        await bot._wait_until_next_timeframe_after(last_analysis)
    bot._interruptible_sleep.assert_awaited_once()

    bot.current_timeframe = None
    bot._interruptible_sleep.reset_mock()
    with patch("src.app.ERROR_WAIT_SHORT", 1):
        await bot._wait_until_next_timeframe_after(last_analysis)
    bot._interruptible_sleep.assert_awaited_with(1)


async def test_resume_logs_a_single_resuming_line_with_the_next_check():

    bot: Any = wait_bot()
    last_analysis = datetime.now(timezone.utc) - timedelta(hours=1)
    next_candle_ms = int((datetime.now(timezone.utc) + timedelta(hours=1)).timestamp() * 1000)

    with patch("src.app.TimeframeValidator") as validator:
        validator.calculate_next_candle_time.return_value = next_candle_ms
        validator.is_same_candle.return_value = True
        await bot._wait_until_next_timeframe_after(last_analysis)

    resuming = [
        call[0][0] for call in bot.logger.info.call_args_list if "Resuming" in call[0][0]
    ]

    assert len(resuming) == 1
    assert "next check at" in resuming[0]


async def test_execute_trading_check_notifies_with_analysis_and_hands_position_to_monitor():
    fixture = trading_check_bot()

    await fixture.bot._execute_trading_check(check_count=1, force_news_update=True, is_candle_close=True)

    fixture.discord_notifier.send_analysis_notification.assert_awaited_once()
    analysis_call = fixture.discord_notifier.send_analysis_notification.await_args
    assert analysis_call.kwargs["channel_id"] == fixture.bot.config.MAIN_CHANNEL_ID
    fixture.position_monitor.handle_new_position.assert_awaited_once()
    fixture.trading_strategy.process_analysis.assert_awaited_once()


async def test_analysis_error_records_a_failed_cycle_and_clears_the_analyzing_marker():
    harness = trading_check_bot()
    harness.market_analyzer.analyze_market = AsyncMock(return_value={"error": "provider down"})

    await harness.bot._execute_trading_check(check_count=1)

    checkpoint = harness.bot._cycle_checkpoints.load()
    assert checkpoint is not None
    assert checkpoint.state == "failed"
    assert checkpoint.detail == "analysis_error"
    assert harness.bot._analyzing_since is None


async def test_hold_records_a_decided_cycle_with_the_hold_reason():
    harness = trading_check_bot()
    harness.market_analyzer.analyze_market = AsyncMock(
        return_value={"analysis": {"signal": "HOLD", "reasoning": "no edge"}}
    )
    harness.trading_strategy.process_analysis = AsyncMock(return_value=None)

    await harness.bot._execute_trading_check(check_count=1)

    checkpoint = harness.bot._cycle_checkpoints.load()
    assert checkpoint is not None
    assert checkpoint.state == "decided"
    assert checkpoint.detail == "hold"
    harness.discord_notifier.send_analysis_notification.assert_not_awaited()


@pytest.mark.parametrize(
    ("signal", "notified"),
    [
        ("HOLD", False),
        ("UNKNOWN", False),
        ("BUY", True),
        ("SELL", True),
        ("UPDATE", True),
        ("CLOSE", True),
        ("LONG", True),
        ("SHORT", True),
        ("CLOSE_LONG", True),
        ("CLOSE_SHORT", True),
    ],
)
async def test_discord_analysis_notifications_cover_only_actionable_signals(signal, notified):
    harness = trading_check_bot()

    await harness.bot._send_discord_notification({"analysis": {"signal": signal}})

    if notified:
        harness.discord_notifier.send_analysis_notification.assert_awaited_once()
    else:
        harness.discord_notifier.send_analysis_notification.assert_not_awaited()


async def test_hold_notification_is_dropped_before_chart_or_note_work():
    harness = trading_check_bot()
    buffer = MagicMock()
    harness.market_analyzer.last_chart_buffer = buffer

    await harness.bot._send_discord_notification(
        {"analysis": {"signal": "HOLD", "reasoning": "no edge"}},
        execution_note="NOT executed note",
    )

    buffer.seek.assert_not_called()
    harness.discord_notifier.send_analysis_notification.assert_not_awaited()


async def test_paper_close_reports_the_booked_exit_without_forwarding():
    executor = MagicMock()
    executor.handle = AsyncMock()
    harness = trading_check_bot(executor_handler=executor)
    harness.bot.config.EXECUTOR_API_ENABLED = False
    harness.market_analyzer.analyze_market = AsyncMock(return_value={"analysis": {"signal": "CLOSE"}})
    harness.trading_strategy.process_analysis = AsyncMock(return_value=None)
    harness.trading_strategy.take_paper_analysis_exit_reason.return_value = "analysis_signal"
    harness.position_monitor.handle_position_closed = AsyncMock()
    harness.bot._send_discord_notification = AsyncMock()
    harness.bot._record_cycle_metric = MagicMock()

    await harness.bot._execute_trading_check(check_count=1)

    harness.position_monitor.handle_position_closed.assert_awaited_once_with("analysis_signal")
    executor.handle.assert_not_awaited()
    checkpoint = harness.bot._cycle_checkpoints.load()
    assert checkpoint is not None and (checkpoint.state, checkpoint.detail) == ("decided", "paper_close")
    assert harness.bot._record_cycle_metric.call_args.kwargs["intent_state"] == "paper_close"
    assert "simulated locally" in harness.bot._send_discord_notification.await_args.kwargs["execution_note"]


@pytest.mark.parametrize("signal", ["HOLD", "BUY", "SELL", "CLOSE"])
async def test_paper_exit_reason_is_reported_once_for_any_signal(signal: str) -> None:
    executor = MagicMock()
    executor.handle = AsyncMock()
    harness = trading_check_bot(executor_handler=executor)
    harness.bot.config.EXECUTOR_API_ENABLED = False
    harness.market_analyzer.analyze_market = AsyncMock(
        return_value={"analysis": {"signal": signal, "reasoning": "test"}}
    )
    harness.trading_strategy.process_analysis = AsyncMock(return_value=None)
    harness.trading_strategy.take_paper_analysis_exit_reason = MagicMock(
        side_effect=["time_decay", None]
    )
    harness.position_monitor.handle_position_closed = AsyncMock()
    harness.bot._send_discord_notification = AsyncMock()
    harness.bot._record_cycle_metric = MagicMock()

    await harness.bot._execute_trading_check(check_count=1)
    await harness.bot._execute_trading_check(check_count=2)

    harness.position_monitor.handle_position_closed.assert_awaited_once_with("time_decay")
    assert harness.trading_strategy.take_paper_analysis_exit_reason.call_count == 2
    assert harness.bot._record_cycle_metric.call_args_list[0].kwargs["intent_state"] == "paper_close"
    assert harness.bot._record_cycle_metric.call_args_list[1].kwargs["intent_state"] is None
    executor.handle.assert_not_awaited()


def entry_signal_harness(
    order_id: str,
    *,
    signal: str = "SELL",
    delivered: bool = True,
) -> tuple[SimpleNamespace, dict[str, Any], TradeDecision, MagicMock]:

    analysis = {
        "signal": signal,
        "entry_price": 77163.94,
        "stop_loss": 78000.0,
        "take_profit": 75000.0,
        "quantity": 0.01,
    }
    decision = TradeDecision(
        timestamp=datetime.now(timezone.utc),
        symbol="BTC/USDC",
        action=signal,
        confidence="HIGH",
        price=77163.94,
        stop_loss=78000.0,
        take_profit=75000.0,
        quantity=0.01,
        reasoning="bearish structure",
        order_id=order_id,
    )
    executor_handler = MagicMock()
    executor_handler.handle = AsyncMock(return_value=delivered)
    harness = trading_check_bot(executor_handler=executor_handler)
    harness.market_analyzer.analyze_market = AsyncMock(return_value={"analysis": analysis})
    harness.trading_strategy.process_analysis = AsyncMock(return_value=decision)
    harness.trading_strategy.executor_query_available = MagicMock(return_value=True)
    harness.trading_strategy.rollback_blocked_entry = AsyncMock()
    return harness, analysis, decision, executor_handler


async def test_duplicate_entry_stays_intent_sent_across_three_cycles():
    harness, _analysis, _decision, executor_handler = entry_signal_harness("order-duplicate-1")
    harness.trading_strategy.resolve_position_intents_after_forward = AsyncMock(return_value="unknown")

    await harness.bot._execute_trading_check(check_count=1)
    first = harness.bot._cycle_checkpoints.load()
    assert first is not None and first.state == "intent_sent"

    await harness.bot._execute_trading_check(check_count=2)
    second = harness.bot._cycle_checkpoints.load()
    assert second is not None
    assert second.state == "intent_sent"
    assert second.detail == "duplicate_intent"

    await harness.bot._execute_trading_check(check_count=3)
    third = harness.bot._cycle_checkpoints.load()
    assert third is not None
    assert third.state == "intent_sent"
    assert third.detail == "duplicate_intent"
    assert executor_handler.handle.await_count == 1


async def test_duplicate_entry_is_suppressed_from_the_ledger_after_a_hold_cycle():
    from src.trading.cycle_state import CycleState

    harness, analysis, _decision, executor_handler = entry_signal_harness("order-ledger-1")

    ledger = harness.trading_strategy.position_intents()
    ledger.record(
        INTENT_ACTION_ENTRY,
        "BTC/USDC",
        key="entry:BTC/USDC:order-previous-1",
        order_id="order-previous-1",
        position_id="BTC/USDC|2026-11-09T08:00:00+00:00",
        decision_hash=hash_decision("SELL", "BTC/USDC", analysis),
        state=INTENT_PENDING,
    )
    harness.bot._cycle_checkpoints.record(
        CycleState.DECIDED, symbol="BTC/USDC", detail="hold"
    )

    await harness.bot._execute_trading_check(check_count=1)

    checkpoint = harness.bot._cycle_checkpoints.load()
    assert checkpoint is not None
    assert checkpoint.state == "intent_sent"
    assert checkpoint.detail == "duplicate_intent"
    executor_handler.handle.assert_not_awaited()


async def test_new_entry_is_not_suppressed_by_the_intent_it_just_registered():
    harness, analysis, decision, executor_handler = entry_signal_harness("order-fresh-1")
    ledger = harness.trading_strategy.position_intents()

    async def process_analysis(result, symbol, market_price=None):
        ledger.record(
            INTENT_ACTION_ENTRY,
            "BTC/USDC",
            key="entry:BTC/USDC:order-fresh-1",
            order_id="order-fresh-1",
            position_id="BTC/USDC|2026-11-09T12:00:00+00:00",
            decision_hash=hash_decision("SELL", "BTC/USDC", analysis),
            state=INTENT_PENDING,
        )
        return decision

    harness.trading_strategy.process_analysis = AsyncMock(side_effect=process_analysis)
    harness.trading_strategy.resolve_position_intents_after_forward = AsyncMock(return_value="unknown")

    await harness.bot._execute_trading_check(check_count=1)

    checkpoint = harness.bot._cycle_checkpoints.load()
    assert checkpoint is not None and checkpoint.detail != "duplicate_intent"
    executor_handler.handle.assert_awaited_once()


@pytest.mark.parametrize("signal", ["BUY", "SELL", "LONG", "SHORT"])
async def test_every_entry_signal_is_suppressed_while_its_intent_is_pending(signal: str):
    harness, analysis, _decision, executor_handler = entry_signal_harness(
        f"order-pending-{signal}", signal=signal
    )
    harness.trading_strategy.position_intents().record(
        INTENT_ACTION_ENTRY,
        "BTC/USDC",
        key=f"entry:BTC/USDC:order-pending-{signal}",
        order_id=f"order-pending-{signal}",
        decision_hash=hash_decision(signal, "BTC/USDC", analysis),
        state=INTENT_PENDING,
    )

    await harness.bot._execute_trading_check(check_count=1)

    checkpoint = harness.bot._cycle_checkpoints.load()
    assert checkpoint is not None and checkpoint.detail == "duplicate_intent"
    executor_handler.handle.assert_not_awaited()


@pytest.mark.parametrize("signal", ["BUY", "SELL", "LONG", "SHORT"])
async def test_failed_forward_rolls_back_every_entry_signal(signal: str):
    harness, _analysis, _decision, _executor_handler = entry_signal_harness(
        f"order-blocked-{signal}", signal=signal, delivered=False
    )

    await harness.bot._execute_trading_check(check_count=1)

    harness.trading_strategy.rollback_blocked_entry.assert_awaited_once()
    checkpoint = harness.bot._cycle_checkpoints.load()
    assert checkpoint is not None
    assert checkpoint.state == "failed"
    assert checkpoint.detail == "forward_failed"


@pytest.mark.parametrize("signal", ["BUY", "SELL", "LONG", "SHORT"])
async def test_every_entry_signal_starts_the_position_monitor(signal: str):
    harness = trading_check_bot()
    decision = TradeDecision(
        timestamp=datetime.now(timezone.utc), symbol="BTC/USDC", action=signal, confidence="HIGH", price=100.0
    )

    await harness.bot._handle_new_position(decision, 100.0)

    harness.position_monitor.handle_new_position.assert_awaited_once_with(100.0)


@pytest.mark.parametrize("signal", ["BUY", "SELL", "LONG", "SHORT"])
def test_every_rejected_entry_signal_is_patched_to_hold(signal: str):
    harness = trading_check_bot()
    result = {"raw_response": '```json\n{"analysis": {"signal": "%s"}}\n```' % signal, "analysis": {"signal": signal}}
    decision = TradeDecision(
        timestamp=datetime.now(timezone.utc), symbol="BTC/USDC", action="HOLD", confidence="HIGH",
        price=100.0, reasoning="R/R below floor",
    )

    harness.bot._patch_rejected_signal_in_response(result, decision)

    assert '"signal": "HOLD"' in result["raw_response"]
    assert "REJECTED: R/R below floor" in result["raw_response"]


class _NoTty:
    def fileno(self) -> int:
        raise OSError("not a tty")


class _ScriptedKeyboard(KeyboardHandler):
    def __init__(self, keys: list[str]):
        super().__init__(logger=MagicMock())
        self._keys = keys

    def _has_input(self) -> bool:
        return bool(self._keys)

    def _read_key(self) -> str | None:
        return self._keys.pop(0) if self._keys else None


async def test_quit_key_runs_every_shutdown_callback(monkeypatch):
    monkeypatch.setattr("src.utils.keyboard_handler.sys.stdin", _NoTty())
    manager = GracefulShutdownManager(
        loop=asyncio.get_running_loop(), logger=MagicMock()
    )
    bot = trading_check_bot(
        shutdown_manager=manager, keyboard_handler=_ScriptedKeyboard(["q"]), discord_notifier=None
    ).bot
    bot.model_manager.close = AsyncMock()
    bot.http_session.close = AsyncMock()

    await bot.initialize()
    bot.register_process_shutdown()
    bot.start_keyboard(force_analysis=True)
    keyboard_task = next(task for task in bot.tasks if task.get_name() == "Keyboard-Handler")
    await asyncio.wait({keyboard_task}, timeout=10)
    assert await manager.wait_for_shutdown(5.0) is True

    bot.model_manager.close.assert_awaited_once()
    bot.http_session.close.assert_awaited_once()
    assert bot.running is False


def test_lifecycle_snapshot_reports_flat_unverified_and_disabled_executor():
    harness = trading_check_bot()
    harness.trading_strategy.current_position = None
    harness.trading_strategy.position_intents = MagicMock(
        return_value=MagicMock(recent=MagicMock(return_value=[]))
    )
    harness.position_monitor.reconciliation = MagicMock(return_value=None)
    harness.position_monitor.verification = MagicMock(
        return_value=("unverified", None, "no exchange verification performed yet")
    )

    snapshot = harness.bot.lifecycle_snapshot()

    assert snapshot["position"]["has_position"] is False
    assert snapshot["position"]["phase"] == "flat"
    assert snapshot["position"]["verification"]["state"] == "unverified"
    assert snapshot["position"]["verification"]["age_seconds"] is None
    assert snapshot["executor"]["enabled"] is False
    assert snapshot["executor"]["state"] == "disabled"
    assert snapshot["brain"]["status"] == "idle"


def test_lifecycle_snapshot_renders_verification_age_in_seconds():
    harness = trading_check_bot()
    harness.trading_strategy.current_position = None
    harness.trading_strategy.position_intents = MagicMock(
        return_value=MagicMock(recent=MagicMock(return_value=[]))
    )
    harness.position_monitor.reconciliation = MagicMock(return_value=None)
    checked = datetime.now(timezone.utc) - timedelta(seconds=30)
    harness.position_monitor.verification = MagicMock(
        return_value=("executor_reported", checked, "protection active")
    )

    snapshot = harness.bot.lifecycle_snapshot()

    age = snapshot["position"]["verification"]["age_seconds"]
    assert age is not None and 29 <= age < 60
    assert snapshot["position"]["verification"]["checked_at"] == checked.isoformat(timespec="seconds")


def test_crash_hooks_write_unhandled_errors_into_errors_log(tmp_path, monkeypatch):
    logger = Logger(logger_name="TestBot", log_dir=str(tmp_path / "logs"))
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    logger.install_crash_handler()

    import src.logger.logger as logger_module

    crash_path = Path(logger_module._CRASH_LOG_PATH)
    assert crash_path == tmp_path / "logs" / "TestBot" / day_stamp() / "errors.log"

    try:
        raise RuntimeError("TEST: fallback writer")
    except RuntimeError as exc:
        Logger._write_fallback_crash(type(exc), exc, exc.__traceback__, "TEST: fallback writer")

    written = crash_path.read_text(encoding="utf-8")
    assert "TEST: fallback writer" in written
    assert "RuntimeError" in written

    for handler in list(logger.handlers):
        base = getattr(handler, "baseFilename", None)
        if base is not None and Path(base) == crash_path:
            handler.close()
            logger.removeHandler(handler)

    crash_path.unlink()
    try:
        raise asyncio.CancelledError("TEST: cancelled from task")
    except asyncio.CancelledError as exc:
        sys.excepthook(type(exc), exc, exc.__traceback__)

    assert "TEST: cancelled from task" in crash_path.read_text(encoding="utf-8")


def test_crash_writer_is_a_noop_without_a_configured_path(monkeypatch):
    monkeypatch.setattr("src.logger.logger._CRASH_LOG_PATH", "")

    try:
        raise RuntimeError("must not be written anywhere")
    except RuntimeError as exc:
        Logger._write_fallback_crash(type(exc), exc, exc.__traceback__)


def test_logger_console_width_follows_the_live_terminal(tmp_path, monkeypatch):

    size = {"value": os.terminal_size((60, 30))}
    monkeypatch.delenv("COLUMNS", raising=False)
    monkeypatch.delenv("LINES", raising=False)
    monkeypatch.setattr(os, "get_terminal_size", lambda *args, **kwargs: size["value"])

    logger = Logger(logger_name="WidthBot", log_dir=str(tmp_path / "logs"))
    console = logger.handlers[0].console
    size["value"] = os.terminal_size((175, 45))

    assert console.width == 175 - int(console.legacy_windows)
    logger.close()


def test_console_line_wraps_at_a_narrow_terminal_instead_of_collapsing(tmp_path):

    terminal = io.StringIO()
    logger = Logger(
        logger_name="NarrowBot",
        log_dir=str(tmp_path / "logs"),
        console=Console(file=terminal, width=46, force_terminal=False, color_system=None),
    )
    logger.info("Successfully deleted 1 expired messages during cleanup")
    logger.close()

    lines = [line.strip() for line in terminal.getvalue().splitlines() if line.strip()]
    assert len(lines) <= 4
    assert all(len(line) > 1 for line in lines)
    assert "Successfully deleted 1 expired messages during cleanup" in " ".join(lines)


def test_console_prefix_carries_the_level_colour(tmp_path):

    terminal = io.StringIO()
    console = Console(
        file=terminal,
        force_terminal=True,
        color_system="truecolor",
        no_color=False,
        width=120,
    )
    logger = Logger(
        logger_name="ColourBot", log_dir=str(tmp_path / "logs"), console=console
    )
    for level in (logging.INFO, logging.WARNING, logging.ERROR, logging.CRITICAL):
        logger.log(level, "Level %d", level)
    logger.close()

    lines = [line for line in terminal.getvalue().splitlines() if line.strip()]
    assert len(lines) == 4
    assert len({line.split("m")[0] for line in lines}) == 4
    for line in lines:
        assert line.startswith("\x1b[")
        assert line.index("\x1b[0m") < line.index("Level ")


def test_console_message_keeps_its_own_dashes(tmp_path):

    terminal = io.StringIO()
    console = Console(file=terminal, force_terminal=False, color_system=None, width=200)
    logger = Logger(
        logger_name="DashBot", log_dir=str(tmp_path / "logs"), console=console
    )
    logger.info("SL 69,600.00 -> 68,750.00 - awaiting executor confirmation")
    logger.close()

    line = terminal.getvalue().strip()
    assert line.endswith("SL 69,600.00 -> 68,750.00 - awaiting executor confirmation")
    assert line.count(" - ") == 2


async def test_unconfirmed_command_is_alerted_to_the_operator() -> None:

    harness = trading_check_bot()
    harness.discord_notifier.send_message = AsyncMock()
    harness.trading_strategy.take_unconfirmed_intent_alert = MagicMock(
        return_value="CLOSE BTC/USDC was not confirmed by the executor"
    )

    await harness.bot._report_unconfirmed_intent()

    calls = harness.discord_notifier.send_message.await_args_list
    assert len(calls) == 1
    assert "was not confirmed by the executor" in calls[0].args[0]
    assert "no proof it was executed" in calls[0].args[0]
    assert calls[0].kwargs["channel_id"] == harness.bot.config.MAIN_CHANNEL_ID


async def test_no_unconfirmed_alert_without_an_unconfirmed_intent() -> None:

    harness = trading_check_bot()
    harness.discord_notifier.send_message = AsyncMock()

    harness.trading_strategy.take_unconfirmed_intent_alert = MagicMock(return_value=None)
    await harness.bot._report_unconfirmed_intent()
    harness.discord_notifier.send_message.assert_not_awaited()


async def test_refused_command_is_alerted_to_the_operator() -> None:

    harness = trading_check_bot()
    harness.discord_notifier.send_message = AsyncMock()
    harness.trading_strategy.take_rejected_intent_alert = MagicMock(
        return_value="UPDATE BTC/USDC was refused by the bot's own policy (progress 14.6% < 15.0%)"
    )

    await harness.bot._report_rejected_intent()

    calls = harness.discord_notifier.send_message.await_args_list
    assert len(calls) == 1
    assert "refused by the bot's own policy" in calls[0].args[0]
    assert "never reached the executor" in calls[0].args[0]


async def test_no_refused_alert_without_a_refused_command() -> None:

    harness = trading_check_bot()
    harness.discord_notifier.send_message = AsyncMock()
    harness.trading_strategy.take_rejected_intent_alert = MagicMock(return_value=None)

    await harness.bot._report_rejected_intent()

    harness.discord_notifier.send_message.assert_not_awaited()


async def test_forwarded_command_is_resolved_through_the_strategy_hook() -> None:

    harness = trading_check_bot()
    harness.trading_strategy.resolve_position_intents_after_forward = AsyncMock(
        return_value="unknown"
    )
    decision = SimpleNamespace(action="CLOSE", order_id="close-1")

    state = await harness.bot._resolve_position_intents(decision, True)

    assert state == "unknown"
    harness.trading_strategy.resolve_position_intents_after_forward.assert_awaited_once_with(
        order_id="close-1", delivered=True
    )


async def test_resolution_is_none_when_the_strategy_hook_fails() -> None:

    harness = trading_check_bot()
    harness.trading_strategy.resolve_position_intents_after_forward = MagicMock(
        side_effect=AttributeError("no hook")
    )

    state = await harness.bot._resolve_position_intents(
        SimpleNamespace(action="BUY", order_id="order-1"), True
    )

    assert state is None


def test_inference_usage_records_cost_delta_and_rolling_window() -> None:

    harness = trading_check_bot()
    bot = harness.bot
    before = {
        "cost_usd": 1.0, "input_tokens": 100.0, "output_tokens": 50.0,
        "cache_read_tokens": 400.0, "cache_write_tokens": 10.0, "cache_reported_calls": 1.0,
    }
    after = {
        "cost_usd": 1.25, "input_tokens": 160.0, "output_tokens": 70.0,
        "cache_read_tokens": 5_400.0, "cache_write_tokens": 60.0, "cache_reported_calls": 2.0,
    }
    bot.model_manager.usage_snapshot = MagicMock(side_effect=[before, after])

    snapshot_before = bot._cost_snapshot()
    usage = bot._inference_usage(snapshot_before)

    assert usage == {
        "inference_cost_usd": 0.25,
        "prompt_tokens": 60.0,
        "completion_tokens": 20.0,
        "cache_read_tokens": 5_000.0,
        "cache_write_tokens": 50.0,
    }
    assert bot._last_inference_cost == 0.25
    assert list(bot._recent_inference_costs) == [0.25]
    assert bot._average_inference_cost() == 0.25


def test_inference_usage_omits_cache_when_the_provider_did_not_report_it() -> None:

    harness = trading_check_bot()
    bot = harness.bot
    before = {
        "cost_usd": 1.0, "input_tokens": 100.0, "output_tokens": 50.0,
        "cache_read_tokens": 400.0, "cache_write_tokens": 10.0, "cache_reported_calls": 2.0,
    }
    after = {
        "cost_usd": 1.25, "input_tokens": 160.0, "output_tokens": 70.0,
        "cache_read_tokens": 400.0, "cache_write_tokens": 10.0, "cache_reported_calls": 2.0,
    }
    bot.model_manager.usage_snapshot = MagicMock(side_effect=[before, after])

    usage = bot._inference_usage(bot._cost_snapshot())

    assert usage is not None
    assert usage["inference_cost_usd"] == 0.25
    assert "cache_read_tokens" not in usage and "cache_write_tokens" not in usage


def test_inference_usage_keeps_an_explicit_zero_cache_report() -> None:

    harness = trading_check_bot()
    bot = harness.bot
    before = {
        "cost_usd": 1.0, "input_tokens": 100.0, "output_tokens": 50.0,
        "cache_read_tokens": 400.0, "cache_write_tokens": 10.0, "cache_reported_calls": 2.0,
    }
    after = {
        "cost_usd": 1.25, "input_tokens": 160.0, "output_tokens": 70.0,
        "cache_read_tokens": 400.0, "cache_write_tokens": 10.0, "cache_reported_calls": 3.0,
    }
    bot.model_manager.usage_snapshot = MagicMock(side_effect=[before, after])

    usage = bot._inference_usage(bot._cost_snapshot())

    assert usage is not None and usage["cache_read_tokens"] == 0.0 and usage["cache_write_tokens"] == 0.0


def test_inference_usage_clamps_a_counter_reset() -> None:

    harness = trading_check_bot()
    bot = harness.bot
    before = {"cost_usd": 1.0, "input_tokens": 100.0, "output_tokens": 50.0}
    after = {"cost_usd": 0.4, "input_tokens": 120.0, "output_tokens": 60.0}
    bot.model_manager.usage_snapshot = MagicMock(side_effect=[before, after])

    usage = bot._inference_usage(bot._cost_snapshot())

    assert usage is not None
    assert usage["inference_cost_usd"] == 0.0
    assert usage["prompt_tokens"] == 20.0
    assert usage["completion_tokens"] == 10.0
    assert list(bot._recent_inference_costs) == [0.0]
    assert bot.logger.debug.called


def test_inference_usage_without_storage_is_no_measurement() -> None:
    harness = trading_check_bot()
    harness.bot.model_manager = None

    assert harness.bot._cost_snapshot() is None
    assert harness.bot._inference_usage({"cost_usd": 0.0, "input_tokens": 0.0, "output_tokens": 0.0}) is None


async def test_analysis_context_shares_one_ev_snapshot() -> None:
    harness = trading_check_bot()
    harness.bot.ev_formatter = EVFrameworkFormatter(make_config(), FormatUtils())
    capital = MagicMock(side_effect=[9000.0, 8000.0])
    harness.bot.statistics_service.get_current_capital = capital
    harness.bot._recent_inference_costs = deque([0.10, 0.30], maxlen=20)

    context = await CryptoTradingBot._build_analysis_context(harness.bot, None, None)

    capital.assert_called_once_with(10000.0)
    assert context["ev_inputs"].capital == 9000.0
    assert context["ev_inputs"].inference_cost_usd == pytest.approx(0.20)
    assert "ev_context" not in context


def test_ev_diagnostics_are_computed_from_the_prompt_cost_snapshot() -> None:
    harness = trading_check_bot()
    harness.bot.ev_formatter = EVFrameworkFormatter(make_config(), FormatUtils())
    harness.bot.statistics_service.get_current_capital = MagicMock(return_value=10070.78)
    harness.bot._recent_inference_costs = deque([0.0116], maxlen=20)
    inputs = harness.bot._ev_inputs()

    diagnostics = harness.bot._ev_diagnostics(
        inputs,
        [
            {
                "side": "SHORT",
                "entry_price": 61595.56,
                "stop_loss": 62750.0,
                "take_profit": 59299.93,
                "size_fraction": 0.02,
                "p_win": 0.4,
            }
        ],
    )

    assert diagnostics["basis"] == "model scenario before execution normalization"
    assert diagnostics["fee_percent"] == pytest.approx(0.00075)
    assert diagnostics["inference_cost_usd"] == pytest.approx(0.0116)
    scenario = diagnostics["scenarios"][0]
    assert scenario["net_ev"] == pytest.approx(0.4239, abs=1e-3)
    assert scenario["threshold"] == pytest.approx(0.4706, abs=1e-3)
    assert scenario["required_p_win"] == pytest.approx(0.4041, abs=1e-3)
    assert scenario["clears_threshold"] is False


def test_ev_diagnostics_skip_an_unusable_scenario_without_a_calculation() -> None:
    harness = trading_check_bot()
    harness.bot.ev_formatter = EVFrameworkFormatter(make_config(), FormatUtils())
    inputs = harness.bot._ev_inputs()

    assert harness.bot._ev_diagnostics(inputs, [{"side": "LONG", "entry_price": 1.0}]) is None
    assert harness.bot._ev_diagnostics(inputs, []) is None
    assert harness.bot._ev_diagnostics(None, [{"side": "LONG"}]) is None


def test_record_cycle_metric_carries_the_ev_diagnostics() -> None:
    harness = trading_check_bot()
    result = {
        "analysis": {"signal": "HOLD"},
        "ev_diagnostics": {"basis": "model scenario before execution normalization", "scenarios": []},
    }

    with patch("src.app.append_cycle") as append:
        harness.bot._record_cycle_metric(
            result=result, decision=None, intent_state=None, latency_ms=1.0
        )

    assert append.call_args.args[1]["ev_diagnostics"]["scenarios"] == []
    assert harness.bot.persistence.data_dir / "metrics" in append.call_args.args[0].parents or (
        append.call_args.args[0] == harness.bot.persistence.data_dir / "metrics" / "cycles.jsonl"
    )


async def test_save_analysis_data_persists_the_system_prompt() -> None:
    harness = trading_check_bot()
    harness.bot.persistence.async_save_previous_response = AsyncMock()
    harness.bot.persistence.save_system_prompt = MagicMock()

    await CryptoTradingBot._save_analysis_data(harness.bot, {
        "raw_response": "raw text",
        "generated_prompt": "user prompt",
        "generated_system_prompt": "system prompt",
    })

    call_args = harness.bot.persistence.async_save_previous_response.await_args
    assert call_args.args[:5] == ("raw text", None, "user prompt", "BTC/USDC", "4h")
    assert call_args.args[5]["outcome"]["action"] is None
    harness.bot.persistence.save_system_prompt.assert_called_once_with("system prompt")


def test_build_cycle_facts_records_candle_indicators_prompt_and_outcome() -> None:
    harness = trading_check_bot()
    stamp_ms = int(datetime(2026, 12, 22, 10, tzinfo=timezone.utc).timestamp() * 1000)
    rows = []
    for index in range(21):
        rows.append([stamp_ms - (20 - index) * 3_600_000, 0.0476, 0.0481, 0.0474, 0.0480, 15_000_000.0])
    rows[-1][5] = 20_600_000.0
    context = AnalysisContext(
        symbol="BTC/USDT",
        current_price=0.04762,
        ohlcv_candles=np.asarray(rows, dtype=float),
        technical_data={"adx": 25.89, "plus_di": 22.98, "minus_di": 26.11, "choppiness": 56.23,
                        "rsi": 48.2, "atr_percent": 1.24, "macd_hist": -0.000123, "vwap": 0.0475},
    )
    harness.market_analyzer.context = context
    result = {
        "technical_data": context.technical_data,
        "prompt_metadata": {"prompt_version": "trading-analysis-prompt-v2.58"},
    }

    facts = harness.bot._build_cycle_facts(
        result,
        TradeDecision(
            timestamp=datetime(2026, 12, 22, 10, tzinfo=timezone.utc),
            symbol="BTC/USDT",
            action="HOLD",
            confidence="HIGH",
            price=0.04762,
        ),
        None,
        CycleState.DECIDED,
        "hold\nreason",
    )

    assert facts["price"] == 0.04762
    assert facts["candle"]["time"] == "2026-12-22 10:00 UTC"
    assert facts["candle"]["volume_ratio_x"] == pytest.approx(20_600_000.0 / 15_000_000.0)
    assert facts["candle"]["volume_samples"] == 20
    assert facts["indicators"] == {
        "adx": 25.89, "plus_di": 22.98, "minus_di": 26.11, "choppiness": 56.23,
        "rsi": 48.2, "atr_percent": 1.24, "macd_hist": -0.000123,
    }
    assert facts["prompt_version"] == "trading-analysis-prompt-v2.58"
    assert facts["outcome"] == {
        "action": "HOLD", "cycle_state": "decided", "cycle_detail": "hold reason", "intent_state": None,
    }


def test_build_cycle_facts_tolerates_missing_context() -> None:
    harness = trading_check_bot()
    harness.market_analyzer.context = None

    facts = harness.bot._build_cycle_facts({}, None, None, None, None)

    assert facts == {
        "price": None,
        "candle": None,
        "indicators": {},
        "prompt_version": None,
        "outcome": {"action": None, "cycle_state": None, "cycle_detail": None, "intent_state": None},
    }


@pytest.mark.parametrize(
    ("decision", "intent_state", "cycle_state", "cycle_detail", "expected_action"),
    [
        pytest.param(None, None, CycleState.DECIDED, "hold", "HOLD", id="ordinary-hold"),
        pytest.param(None, "paper_close", CycleState.DECIDED, "paper_close", "CLOSE", id="realized-paper-close"),
        pytest.param(None, None, CycleState.SKIPPED, "paper_quote_unavailable", None, id="unbooked-paper-close"),
        pytest.param(None, None, CycleState.SKIPPED, "stale_position", None, id="stale-recommendation"),
        pytest.param(None, None, CycleState.INTENT_SENT, "duplicate_intent", None, id="duplicate-intent"),
    ],
)
def test_build_cycle_facts_action_reflects_the_realized_outcome(
    decision: TradeDecision | None,
    intent_state: str | None,
    cycle_state: CycleState,
    cycle_detail: str,
    expected_action: str | None,
) -> None:
    harness = trading_check_bot()
    harness.market_analyzer.context = AnalysisContext(symbol="BTC/USDT")

    facts = harness.bot._build_cycle_facts(
        {}, decision, intent_state, cycle_state, cycle_detail
    )

    assert facts["outcome"] == {
        "action": expected_action,
        "cycle_state": str(cycle_state),
        "cycle_detail": cycle_detail,
        "intent_state": intent_state,
    }


async def test_analysis_context_scopes_history_to_the_current_pair() -> None:
    harness = trading_check_bot()
    harness.bot.current_symbol = "ETH/USDT"
    harness.bot.current_timeframe = "1h"
    harness.bot.persistence.async_load_previous_response = AsyncMock(return_value={
        "response": "eth cycle",
        "symbol": "ETH/USDT",
        "timeframe": "1h",
        "earlier_responses": [
            {"response": "eth older", "symbol": "ETH/USDT", "timeframe": "1h", "timestamp": "t1"},
            {"response": "btc cycle", "symbol": "BTC/USDC", "timeframe": "4h", "timestamp": "t2"},
            {"response": "legacy", "timestamp": "t3"},
        ],
    })

    context = await CryptoTradingBot._build_analysis_context(harness.bot, None, None)

    assert context["previous_response"] == "eth cycle"
    assert [entry["response"] for entry in context["earlier_responses"]] == ["eth older"]


async def test_analysis_context_ignores_a_previous_cycle_from_another_pair() -> None:
    harness = trading_check_bot()
    harness.bot.persistence.async_load_previous_response = AsyncMock(return_value={
        "response": "eth cycle",
        "symbol": "ETH/USDT",
        "timeframe": "1h",
        "earlier_responses": [{"response": "eth older", "symbol": "ETH/USDT", "timeframe": "1h"}],
    })

    context = await CryptoTradingBot._build_analysis_context(harness.bot, None, None)

    assert context["previous_response"] is None
    assert context["earlier_responses"] == []


async def test_analysis_context_carries_previous_cycle_facts() -> None:
    harness = trading_check_bot()
    harness.bot.current_symbol = "ETH/USDT"
    harness.bot.current_timeframe = "1h"
    harness.bot.persistence.async_load_previous_response = AsyncMock(return_value={
        "response": "eth cycle",
        "symbol": "ETH/USDT",
        "timeframe": "1h",
        "cycle_facts": {"price": 1.25},
        "earlier_responses": [],
    })

    context = await CryptoTradingBot._build_analysis_context(harness.bot, None, None)

    assert context["previous_cycle_facts"] == {"price": 1.25}


def test_previous_response_round_trips_cycle_facts_without_rolling_them(tmp_path) -> None:
    persistence = PersistenceManager(null_logger(), data_dir=str(tmp_path))
    persistence.save_previous_response(
        "raw1", prompt="p1", symbol="BTC/USDC", timeframe="1h", cycle_facts={"price": 1.5}
    )
    assert persistence.load_previous_response()["cycle_facts"] == {"price": 1.5}

    persistence.save_previous_response(
        "raw2", prompt="p2", symbol="BTC/USDC", timeframe="1h", cycle_facts={"price": 2.0}
    )
    loaded = persistence.load_previous_response()

    assert loaded["cycle_facts"] == {"price": 2.0}
    assert len(loaded["earlier_responses"]) == 1
    assert "cycle_facts" not in loaded["earlier_responses"][0]


def test_the_saved_system_prompt_lands_on_disk(tmp_path) -> None:
    persistence = PersistenceManager(null_logger(), data_dir=str(tmp_path))

    persistence.save_system_prompt("## EXPECTED VALUE FRAMEWORK\nfee 0.150%")

    saved = json.loads((tmp_path / "system_prompt.json").read_text(encoding="utf-8"))
    assert saved["system_prompt"] == "## EXPECTED VALUE FRAMEWORK\nfee 0.150%"
    assert saved["timestamp"]


def test_record_cycle_metric_writes_cost_and_token_fields() -> None:
    harness = trading_check_bot()
    result = {
        "analysis": {"signal": "BUY"},
        "provider": "deepseek",
        "model": "deepseek-flash",
    }

    with patch("src.app.append_cycle") as append:
        harness.bot._record_cycle_metric(
            result=result,
            decision=SimpleNamespace(action="BUY"),
            intent_state="pending",
            latency_ms=12.3,
            inference_usage={
                "inference_cost_usd": 0.1234567,
                "prompt_tokens": 100.0,
                "completion_tokens": 50.0,
                "cache_read_tokens": 4_000.0,
                "cache_write_tokens": 120.0,
            },
        )

    record = append.call_args.args[1]
    assert record["inference_cost_usd"] == 0.123457
    assert record["prompt_tokens"] == 100
    assert record["completion_tokens"] == 50
    assert record["cache_read_tokens"] == 4_000
    assert record["cache_write_tokens"] == 120
    assert record["provider"] == "deepseek"
    assert record["model"] == "deepseek-flash"


def test_record_cycle_metric_without_usage_keeps_provider_but_no_cost() -> None:
    harness = trading_check_bot()
    result = {
        "analysis": {"signal": "HOLD"},
        "provider": "deepseek",
        "model": "deepseek-flash",
    }

    with patch("src.app.append_cycle") as append:
        harness.bot._record_cycle_metric(
            result=result,
            decision=None,
            intent_state=None,
            latency_ms=12.3,
        )

    record = append.call_args.args[1]
    assert "inference_cost_usd" not in record
    assert "prompt_tokens" not in record
    assert "completion_tokens" not in record
    assert "cache_read_tokens" not in record
    assert "cache_write_tokens" not in record
    assert record["provider"] == "deepseek"


def test_record_cycle_metric_carries_confidence_and_factors_for_a_hold() -> None:
    harness = trading_check_bot()
    result = {
        "analysis": {
            "signal": "HOLD",
            "confidence": 0,
            "confluence_factors": {
                "trend_alignment": 45.0,
                "momentum_strength": 55.5,
                "pattern_quality": 90.0,
            },
        },
    }

    with patch("src.app.append_cycle") as append:
        harness.bot._record_cycle_metric(
            result=result,
            decision=None,
            intent_state=None,
            latency_ms=12.3,
        )

    record = append.call_args.args[1]
    assert record["signal"] == "HOLD"
    assert record["confidence"] == 0
    assert record["confluence_factors"] == {
        "trend_alignment": 45.0,
        "momentum_strength": 55.5,
        "pattern_quality": 90.0,
    }


def test_record_cycle_metric_drops_invalid_scores_but_keeps_the_record() -> None:
    harness = trading_check_bot()
    result = {
        "analysis": {
            "signal": "HOLD",
            "confidence": 130,
            "confluence_factors": {
                "trend_alignment": True,
                "momentum_strength": "55",
                "volume_support": float("nan"),
                "pattern_quality": 140.0,
                "support_resistance_strength": 78.0,
                "unknown_factor": 50.0,
            },
        },
    }

    with patch("src.app.append_cycle") as append:
        harness.bot._record_cycle_metric(
            result=result,
            decision=None,
            intent_state=None,
            latency_ms=12.3,
        )

    record = append.call_args.args[1]
    assert "confidence" not in record
    assert record["confluence_factors"] == {"support_resistance_strength": 78.0}
    assert record["signal"] == "HOLD"


def test_record_cycle_metric_carries_the_news_the_model_saw() -> None:
    harness = trading_check_bot()
    result = {
        "analysis": {"signal": "BUY"},
        "article_urls": {"Bitcoin ETF inflows return": "https://example.com/a"},
        "rag_query": "btc price rally breakout",
    }

    with patch("src.app.append_cycle") as append:
        harness.bot._record_cycle_metric(
            result=result,
            decision=SimpleNamespace(action="BUY"),
            intent_state="pending",
            latency_ms=12.3,
        )

    record = append.call_args.args[1]
    assert record["news"] == {
        "query": "btc price rally breakout",
        "articles": [{"title": "Bitcoin ETF inflows return", "url": "https://example.com/a"}],
    }


def test_record_cycle_metric_omits_news_when_the_cycle_had_none() -> None:
    harness = trading_check_bot()

    with patch("src.app.append_cycle") as append:
        harness.bot._record_cycle_metric(
            result={"analysis": {"signal": "HOLD"}},
            decision=None,
            intent_state=None,
            latency_ms=12.3,
        )

    assert "news" not in append.call_args.args[1]


async def test_execute_trading_check_records_the_measured_cost() -> None:
    harness = trading_check_bot()
    harness.market_analyzer.analyze_market.return_value = {
        "analysis": {"signal": "HOLD", "confidence": 50},
        "raw_response": '{"analysis": {}}',
        "provider": "deepseek",
        "model": "deepseek-flash",
    }
    harness.bot.model_manager.usage_snapshot = MagicMock(
        side_effect=[
            {"cost_usd": 1.0, "input_tokens": 100.0, "output_tokens": 50.0},
            {"cost_usd": 1.25, "input_tokens": 160.0, "output_tokens": 70.0},
        ]
    )

    await harness.bot._execute_trading_check(check_count=1)

    records = load_cycles(harness.bot.persistence.data_dir / "metrics" / "cycles.jsonl")
    record = records[-1]
    assert record["inference_cost_usd"] == 0.25
    assert record["prompt_tokens"] == 60
    assert record["completion_tokens"] == 20
    assert record["provider"] == "deepseek"
    assert record["model"] == "deepseek-flash"


async def test_execute_trading_check_records_cost_on_analysis_error() -> None:
    harness = trading_check_bot()
    harness.market_analyzer.analyze_market.return_value = {"error": "provider down"}
    harness.bot.model_manager.usage_snapshot = MagicMock(
        side_effect=[
            {"cost_usd": 1.0, "input_tokens": 100.0, "output_tokens": 50.0},
            {"cost_usd": 1.10, "input_tokens": 120.0, "output_tokens": 60.0},
        ]
    )

    await harness.bot._execute_trading_check(check_count=1)

    records = load_cycles(harness.bot.persistence.data_dir / "metrics" / "cycles.jsonl")
    record = records[-1]
    assert record["error"] == "provider down"
    assert record["inference_cost_usd"] == 0.1
    assert record["prompt_tokens"] == 20
    assert "provider" not in record
    assert "confidence" not in record
    assert "confluence_factors" not in record


def test_seed_inference_costs_reads_valid_values_only() -> None:
    harness = trading_check_bot()
    path = harness.bot.persistence.data_dir / "metrics" / "cycles.jsonl"
    append_cycle(path, {"inference_cost_usd": 0.10})
    append_cycle(path, {"inference_cost_usd": 0.0})
    append_cycle(path, {"inference_cost_usd": None})
    append_cycle(path, {"inference_cost_usd": float("nan")})
    harness.bot._recent_inference_costs.clear()

    harness.bot._seed_inference_costs()

    assert list(harness.bot._recent_inference_costs) == [0.10, 0.0]


def test_execution_note_reports_a_pending_command_as_not_confirmed() -> None:

    harness = trading_check_bot()
    result = {"analysis": {"signal": "CLOSE"}}
    decision = SimpleNamespace(action="CLOSE", order_id="close-1")

    pending_note = harness.bot._build_execution_note(
        result, decision, False, None, intent_state="pending"
    )
    unknown_note = harness.bot._build_execution_note(
        result, decision, False, None, intent_state="unknown"
    )
    confirmed_note = harness.bot._build_execution_note(
        result, decision, False, None, intent_state="confirmed"
    )
    missing_note = harness.bot._build_execution_note(result, decision, False, None)

    assert pending_note is not None and "UNCONFIRMED" in pending_note
    assert unknown_note is not None and "UNCONFIRMED" in unknown_note
    assert "local state" in pending_note.lower() or "do NOT count" in pending_note
    assert confirmed_note is None, "a confirmed command is an execution — no disclaimer"
    assert missing_note is None, "no intent layer (test double) keeps the legacy behaviour"


def test_execution_note_names_a_suppressed_duplicate_instead_of_an_exit() -> None:

    harness = trading_check_bot()
    harness.bot.trading_strategy.current_position = None

    note = harness.bot._build_execution_note(
        {"analysis": {"signal": "BUY"}}, None, False, None, duplicate_suppressed=True
    )

    assert note is not None
    assert "already pending" in note
    assert "exit detected" not in note


async def test_a_cycle_that_raises_does_not_leave_the_analyzing_marker_behind():
    harness = trading_check_bot()
    harness.bot._cycle_checkpoints.record = MagicMock(side_effect=OSError("checkpoint disk full"))

    with pytest.raises(OSError):
        await harness.bot._execute_trading_check(check_count=1)

    assert harness.bot._analyzing_since is None


async def test_run_waits_for_exchange_connectivity_before_analyzing():
    bot = wait_bot()
    exchange = MagicMock()
    bot.exchange_manager.find_symbol_on = AsyncMock(
        side_effect=[None, None, exchange]
    )
    bot.exchange_manager.unavailable_reason = MagicMock(return_value="dns down")
    bot.trading_strategy.current_position = None
    bot.persistence.get_last_analysis_time = MagicMock(return_value=None)
    bot._fetch_current_ticker = AsyncMock(return_value=None)

    async def stop_after_first_check(*_args, **_kwargs):
        bot.running = False

    bot._execute_trading_check = AsyncMock(side_effect=stop_after_first_check)

    await bot.run("BTC/USDC", "4h")

    assert bot.exchange_manager.find_symbol_on.await_count == 3
    bot.market_analyzer.initialize_for_symbol.assert_called_once_with(
        symbol="BTC/USDC", exchange=exchange, timeframe="4h"
    )
    assert bot._interruptible_sleep.await_args_list[:2] == [
        call(30, respect_force_analysis=False),
        call(60, respect_force_analysis=False),
    ]
    assert bot.running is False


async def test_run_stops_cleanly_when_shutdown_arrives_while_waiting():
    bot = wait_bot()
    bot.exchange_manager.find_symbol_on = AsyncMock(return_value=None)
    bot.exchange_manager.unavailable_reason = MagicMock(return_value="dns down")

    async def stop(_seconds, respect_force_analysis=True):
        bot.running = False
        return False

    bot._interruptible_sleep = AsyncMock(side_effect=stop)

    await bot.run("BTC/USDC", "4h")

    assert bot.exchange_manager.find_symbol_on.await_count == 1
    bot.market_analyzer.initialize_for_symbol.assert_not_called()
    assert bot.running is False


async def test_run_stops_without_retrying_when_the_pair_is_missing_from_loaded_markets():
    bot = wait_bot()
    bot.exchange_manager.find_symbol_on = AsyncMock(return_value=None)
    bot.exchange_manager.unavailable_reason = MagicMock(return_value="")
    bot._interruptible_sleep = AsyncMock()

    await bot.run("BTC/USDC", "4h")

    assert bot.exchange_manager.find_symbol_on.await_count == 1
    bot._interruptible_sleep.assert_not_awaited()
    bot.market_analyzer.initialize_for_symbol.assert_not_called()
    assert bot.running is False
    assert "is not listed" in bot.logger.error.call_args.args[0]


async def test_a_finished_cycle_publishes_the_dashboard_snapshot() -> None:
    harness = trading_check_bot()
    harness.bot.dashboard_state = MagicMock()
    harness.bot.dashboard_state.update_price = AsyncMock()
    harness.bot.dashboard_state.publish_cycle = AsyncMock()

    await harness.bot._execute_trading_check(check_count=1, force_news_update=True, is_candle_close=True)

    harness.bot.dashboard_state.publish_cycle.assert_awaited_once_with()


async def test_a_failed_analysis_still_publishes_the_dashboard_snapshot() -> None:
    harness = trading_check_bot()
    harness.market_analyzer.analyze_market = AsyncMock(return_value={"error": "model exploded"})
    harness.bot.dashboard_state = MagicMock()
    harness.bot.dashboard_state.publish_cycle = AsyncMock()

    await harness.bot._execute_trading_check(check_count=1, force_news_update=True, is_candle_close=True)

    harness.bot.dashboard_state.publish_cycle.assert_awaited_once_with()


async def test_a_market_knowledge_update_invalidates_the_news_panel() -> None:
    bot = wait_bot()
    bot.config.RAG_UPDATE_TIMEOUT = 5
    bot.dashboard_state = MagicMock()
    bot.dashboard_state.publish_news = AsyncMock()
    bot.rag_engine.update_if_needed = AsyncMock(return_value=True)

    await bot._execute_market_knowledge_update(force_news_update=True)

    bot.dashboard_state.publish_news.assert_awaited_once_with()


async def test_a_skipped_market_knowledge_update_leaves_the_news_panel_alone() -> None:
    bot = wait_bot()
    bot.config.RAG_UPDATE_TIMEOUT = 5
    bot.dashboard_state = MagicMock()
    bot.dashboard_state.publish_news = AsyncMock()
    bot.rag_engine.update_if_needed = AsyncMock(return_value=False)

    await bot._execute_market_knowledge_update(force_news_update=True)

    bot.dashboard_state.publish_news.assert_not_awaited()


async def test_the_market_stream_starts_only_for_a_production_binance_exchange() -> None:
    bot = wait_bot()
    bot.config.EXCHANGE_SANDBOX = False
    bot.current_symbol = "BTC/USDC"
    bot.current_exchange_id = "kucoin"

    await bot._start_market_stream()

    assert bot._market_stream is None

    bot.current_exchange_id = "binance"
    bot.config.EXCHANGE_SANDBOX = True
    await bot._start_market_stream()
    assert bot._market_stream is None


async def test_a_trade_print_updates_the_price_and_publishes_at_most_once_a_second() -> None:
    bot = wait_bot()
    bot.config.EXCHANGE_SANDBOX = False
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    bot.dashboard_state = MagicMock()
    bot.dashboard_state.update_price = AsyncMock()
    bot.dashboard_state.broadcast_price = AsyncMock()
    bot.trading_strategy.current_position = MagicMock()
    bot.trading_strategy.record_market_print = AsyncMock(return_value=True)

    await bot._on_market_print(MarketPrint(price=101.0, timestamp_ms=now_ms))
    await bot._on_market_print(MarketPrint(price=102.0, timestamp_ms=now_ms + 1))

    assert bot.dashboard_state.update_price.await_count == 2
    bot.dashboard_state.broadcast_price.assert_awaited_once()
    assert bot.dashboard_state.broadcast_price.await_args.args[0] == 101.0
    assert [call.args[0] for call in bot.trading_strategy.record_market_print.await_args_list] == [
        101.0, 102.0,
    ]


async def test_trade_prints_track_excursions_without_a_dashboard() -> None:
    bot = wait_bot()
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    bot.dashboard_state = None
    bot.trading_strategy.current_position = MagicMock()
    bot.trading_strategy.record_market_print = AsyncMock(return_value=True)

    await bot._on_market_print(MarketPrint(price=101.0, timestamp_ms=now_ms))

    bot.trading_strategy.record_market_print.assert_awaited_once_with(101.0)


async def test_a_trade_print_while_flat_does_not_publish() -> None:
    bot = wait_bot()
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    bot.dashboard_state = MagicMock()
    bot.dashboard_state.update_price = AsyncMock()
    bot.dashboard_state.broadcast_price = AsyncMock()
    bot.trading_strategy.current_position = None

    await bot._on_market_print(MarketPrint(price=101.0, timestamp_ms=now_ms))

    bot.dashboard_state.update_price.assert_awaited_once_with(
        101.0, datetime.fromtimestamp(now_ms / 1000.0, tz=timezone.utc)
    )
    bot.dashboard_state.broadcast_price.assert_not_awaited()


async def test_the_reference_take_profit_prefers_a_fresh_trade_print() -> None:
    bot = wait_bot()
    bot.config.EXCHANGE_SANDBOX = False
    bot.config.CRYPTO_PAIR = "BTC/USDC"
    bot.current_exchange_id = "binance"
    bot.current_symbol = "BTC/USDC"
    bot.current_exchange = MagicMock()
    bot.current_exchange.fetch_trades = AsyncMock()
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    bot._market_stream = MagicMock()
    bot._market_stream.latest = MagicMock(
        return_value=MarketPrint(price=71234.5, timestamp_ms=now_ms)
    )

    assert await bot.reference_take_profit_price() == 71234.5
    bot.current_exchange.fetch_trades.assert_not_awaited()
