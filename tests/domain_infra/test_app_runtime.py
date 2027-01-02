

import asyncio
import signal
import tempfile
from collections import deque
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, call, patch

import numpy as np
import pytest

from src.analyzer.analysis_context import AnalysisContext
from src.analyzer.formatters.ev_formatter import EVFrameworkFormatter
from src.app import BotServices, CryptoTradingBot
from src.managers.cycle_metrics import load_cycles
from src.platforms.binance_trade_stream import MarketPrint
from src.trading.cycle_state import hash_decision
from src.trading.data_models import TradeDecision
from src.trading.executor_handler import ExecutorHandler
from src.trading.executor_reconciliation import PositionIntentLedger
from src.trading.lifecycle import INTENT_ACTION_ENTRY, INTENT_PENDING, CycleState
from src.utils.format_utils import FormatUtils
from src.utils.graceful_shutdown_manager import GracefulShutdownManager
from src.utils.keyboard_handler import KeyboardHandler
from tests.conftest import make_config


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
    persistence.get_last_analysis_time = MagicMock(return_value=datetime.now(UTC))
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
    position_monitor.start = AsyncMock()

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


async def test_local_exit_recommendation_is_forwarded_never_closed_locally() -> None:

    from src.trading.data_models import TradeDecision

    executor_handler = MagicMock()
    executor_handler.handle = AsyncMock(return_value=True)
    harness = trading_check_bot(executor_handler=executor_handler)
    decision = TradeDecision(
        timestamp=datetime.now(UTC),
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
        timestamp=datetime.now(UTC),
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
        timestamp=datetime.now(UTC), symbol="BTC/USDC", action=signal, confidence="HIGH", price=100.0
    )

    await harness.bot._handle_new_position(decision, 100.0)

    harness.position_monitor.handle_new_position.assert_awaited_once_with(100.0)


@pytest.mark.parametrize("signal", ["BUY", "SELL", "LONG", "SHORT"])
def test_every_rejected_entry_signal_is_patched_to_hold(signal: str):
    harness = trading_check_bot()
    result = {
        "raw_response": f'```json\n{{"analysis": {{"signal": "{signal}"}}}}\n```',
        "analysis": {"signal": signal},
    }
    decision = TradeDecision(
        timestamp=datetime.now(UTC), symbol="BTC/USDC", action="HOLD", confidence="HIGH",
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
    stamp_ms = int(datetime(2026, 12, 22, 10, tzinfo=UTC).timestamp() * 1000)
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
            timestamp=datetime(2026, 12, 22, 10, tzinfo=UTC),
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
    now_ms = int(datetime.now(UTC).timestamp() * 1000)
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


async def test_the_reference_take_profit_prefers_a_fresh_trade_print() -> None:
    bot = wait_bot()
    bot.config.EXCHANGE_SANDBOX = False
    bot.config.CRYPTO_PAIR = "BTC/USDC"
    bot.current_exchange_id = "binance"
    bot.current_symbol = "BTC/USDC"
    bot.current_exchange = MagicMock()
    bot.current_exchange.fetch_trades = AsyncMock()
    now_ms = int(datetime.now(UTC).timestamp() * 1000)
    bot._market_stream = MagicMock()
    bot._market_stream.latest = MagicMock(
        return_value=MarketPrint(price=71234.5, timestamp_ms=now_ms)
    )

    assert await bot.reference_take_profit_price() == 71234.5
    bot.current_exchange.fetch_trades.assert_not_awaited()


def run_cycle_bot() -> tuple[SimpleNamespace, list[bool]]:
    harness = trading_check_bot()
    bot = harness.bot
    bot.persistence.get_last_analysis_time = MagicMock(return_value=datetime.now(UTC))
    bot._wait_until_next_timeframe_after = AsyncMock()
    bot._await_exchange_connectivity = AsyncMock(return_value=(MagicMock(), "binance"))
    bot._start_market_stream = AsyncMock()
    bot._fetch_current_ticker = AsyncMock(return_value=None)
    bot.trading_strategy.current_position = None
    bot._interruptible_sleep = AsyncMock(return_value=False)
    waits: list[bool] = []

    async def wait_for_next(*, startup: bool = False):
        waits.append(startup)
        bot.running = False
        return False

    bot._wait_for_next_timeframe = AsyncMock(side_effect=wait_for_next)
    return harness, waits


def test_the_startup_schedule_uses_the_latest_cycle_checkpoint() -> None:
    harness = trading_check_bot()
    bot = harness.bot
    older = datetime.now(UTC) - timedelta(days=2)
    checkpoint = bot._cycle_checkpoints.record(
        CycleState.FAILED, symbol="BTC/USDC", detail="analysis_error"
    )
    checkpoint_time = datetime.fromisoformat(checkpoint.ts)

    assert bot._last_cycle_time(older) == checkpoint_time
    newer = checkpoint_time + timedelta(hours=1)
    assert bot._last_cycle_time(newer) == newer


async def test_run_waits_for_the_next_timeframe_after_a_post_response_error() -> None:
    harness, waits = run_cycle_bot()
    harness.bot._ev_diagnostics = MagicMock(side_effect=RuntimeError("post-response boom"))

    await harness.bot.run("BTC/USDC", "4h")

    assert waits == [False]
    harness.market_analyzer.analyze_market.assert_awaited_once()
    harness.bot._interruptible_sleep.assert_not_awaited()
    checkpoint = harness.bot._cycle_checkpoints.load()
    assert checkpoint is not None
    assert (checkpoint.state, checkpoint.detail) == ("failed", "analysis_error")
    assert harness.bot._analysis_response_received is True


async def test_run_keeps_the_short_retry_for_an_error_before_the_model_answer() -> None:
    harness = trading_check_bot()
    bot = harness.bot
    bot.persistence.get_last_analysis_time = MagicMock(return_value=datetime.now(UTC))
    bot._wait_until_next_timeframe_after = AsyncMock()
    bot._await_exchange_connectivity = AsyncMock(return_value=(MagicMock(), "binance"))
    bot._start_market_stream = AsyncMock()
    bot._fetch_current_ticker = AsyncMock(return_value=None)
    bot.trading_strategy.current_position = None
    harness.market_analyzer.analyze_market = AsyncMock(side_effect=RuntimeError("provider down"))
    sleeps: list[float] = []

    async def stop(seconds: float, respect_force_analysis: bool = True):
        sleeps.append(seconds)
        bot.running = False
        return False

    bot._interruptible_sleep = AsyncMock(side_effect=stop)
    bot._wait_for_next_timeframe = AsyncMock()

    await bot.run("BTC/USDC", "4h")

    assert sleeps == [60]
    bot._wait_for_next_timeframe.assert_not_awaited()
    assert bot._cycle_checkpoints.load() is None
    assert bot._analysis_response_received is False


async def test_a_post_response_error_in_one_profile_does_not_skip_the_second_profile() -> None:
    first, first_waits = run_cycle_bot()
    second, second_waits = run_cycle_bot()
    first.bot._ev_diagnostics = MagicMock(side_effect=RuntimeError("post-response boom"))
    second.market_analyzer.analyze_market = AsyncMock(
        return_value={"analysis": {"signal": "HOLD", "confidence": 50, "reasoning": "Wait."}}
    )
    second.bot.trading_strategy.process_analysis = AsyncMock(return_value=None)

    await asyncio.gather(
        first.bot.run("BTC/USDC", "4h"),
        second.bot.run("ETH/USDT", "4h"),
    )

    assert first_waits == [False]
    assert second_waits == [False]
    assert first.bot._cycle_checkpoints.path != second.bot._cycle_checkpoints.path
    first_checkpoint = first.bot._cycle_checkpoints.load()
    second_checkpoint = second.bot._cycle_checkpoints.load()
    assert (first_checkpoint.state, first_checkpoint.detail) == ("failed", "analysis_error")
    assert first_checkpoint.symbol == "BTC/USDC"
    assert (second_checkpoint.state, second_checkpoint.detail) == ("decided", "hold")
    assert second_checkpoint.symbol == "ETH/USDT"
    assert second.bot._analysis_response_received is True


async def test_a_paper_exit_booked_before_a_post_response_error_is_reported_on_the_next_cycle() -> None:
    harness = trading_check_bot()
    bot = harness.bot
    bot.config.EXECUTOR_API_ENABLED = False
    bot.market_analyzer.analyze_market = AsyncMock(
        return_value={"analysis": {"signal": "CLOSE", "confidence": 80}}
    )
    bot.trading_strategy.process_analysis = AsyncMock(return_value=None)
    bot.trading_strategy.take_paper_analysis_exit_reason = MagicMock(
        side_effect=["analysis_signal", None]
    )
    harness.position_monitor.handle_position_closed = AsyncMock()
    bot._protection_snapshot = MagicMock(side_effect=[None, RuntimeError("post-close boom")])

    with pytest.raises(RuntimeError, match="post-close boom"):
        await bot._execute_trading_check(check_count=1)

    harness.position_monitor.handle_position_closed.assert_awaited_once_with("analysis_signal")
    checkpoint = bot._cycle_checkpoints.load()
    assert (checkpoint.state, checkpoint.detail) == ("failed", "analysis_error")
    bot._protection_snapshot = MagicMock(return_value=None)
    bot.market_analyzer.analyze_market = AsyncMock(
        return_value={"analysis": {"signal": "HOLD", "confidence": 50}}
    )

    await bot._execute_trading_check(check_count=2)

    harness.position_monitor.handle_position_closed.assert_awaited_once_with("analysis_signal")
    assert bot.trading_strategy.take_paper_analysis_exit_reason.call_count == 2
    checkpoint = bot._cycle_checkpoints.load()
    assert (checkpoint.state, checkpoint.detail) == ("decided", "hold")


async def test_a_position_left_by_a_swallowed_strategy_failure_is_still_monitored() -> None:
    harness = trading_check_bot()
    harness.bot.market_analyzer.analyze_market = AsyncMock(
        return_value={"analysis": {"signal": "BUY", "confidence": 80}}
    )
    harness.bot.trading_strategy.current_position = None

    async def process_analysis(result, symbol, market_price=None):
        harness.bot.trading_strategy.current_position = object()

    harness.bot.trading_strategy.process_analysis = AsyncMock(side_effect=process_analysis)

    await harness.bot._execute_trading_check(check_count=1)

    harness.position_monitor.start.assert_awaited_once()


async def test_a_post_response_error_after_forwarding_does_not_resend_the_same_order() -> None:
    harness, _analysis, _decision, executor_handler = entry_signal_harness("order-once-1")
    harness.bot._save_analysis_data = AsyncMock(side_effect=RuntimeError("post-forward boom"))

    with pytest.raises(RuntimeError, match="post-forward boom"):
        await harness.bot._execute_trading_check(check_count=1)

    executor_handler.handle.assert_awaited_once()
    checkpoint = harness.bot._cycle_checkpoints.load()
    assert checkpoint.state == "intent_sent"
    harness.bot._save_analysis_data = AsyncMock()

    await harness.bot._execute_trading_check(check_count=2)

    assert executor_handler.handle.await_count == 1
    checkpoint = harness.bot._cycle_checkpoints.load()
    assert checkpoint.detail == "duplicate_intent"
