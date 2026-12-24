

from __future__ import annotations

import asyncio
import json
import math
import tempfile
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.parsing.unified_parser import UnifiedParser
from src.platforms.binance_trade_stream import MarketPrint
from src.trading.data_models import Position
from src.trading.lifecycle import INTENT_ACTION_CLOSE, INTENT_ACTION_UPDATE
from src.trading.exit_monitor import ExitMonitor
from src.trading.guards import GuardResult
from src.trading.guards.configured_symbol import ConfiguredSymbolGuard
from src.trading.guards.max_position_size import MaxPositionSizeGuard
from src.trading.guards.pipeline import GuardPipeline
from src.trading.market_conditions_extractor import MarketConditionsExtractor
from src.trading.order_lifecycle import OrderIntent, OrderLifecycle
from src.trading.position_extractor import PositionExtractor
from src.trading.position_status_monitor import (
    HARD_EXIT_MISSING_PRICE_RETRY_SECONDS,
    PositionStatusMonitor,
)
from src.trading.stop_loss_tightening_policy import StopLossTighteningPolicy
from src.trading.trading_strategy import LocalExitRequest, TradingStrategy
from src.utils.format_utils import FormatUtils
from tests.conftest import (
    make_config,
    make_market_conditions,
    make_position,
    mock_brain,
    mock_extractor,
    mock_persistence,
    mock_statistics,
    null_logger,
)

CAPITAL = 10000.0
CONFIG_PAIR = "BTC/USDC"
NOW = datetime(2026, 4, 30, 12, 0, tzinfo=timezone.utc)
PARSER = UnifiedParser(logger=null_logger(), format_utils=FormatUtils())
EXTRACTOR = PositionExtractor()


class GuardDouble:
    name = "guard"

    def check(self, order: OrderIntent, /, *, capital: float, config: Any) -> GuardResult:
        return GuardResult(guard_name=self.name, passed=True, reason="passed", metadata={})


class PassingGuard(GuardDouble):
    name = "passing_guard"


class RejectingGuard(GuardDouble):
    name = "rejecting_guard"

    def check(self, order: OrderIntent, /, *, capital: float, config: Any) -> GuardResult:
        return GuardResult(guard_name=self.name, passed=False, reason="blocked by test guard")


class FaultyGuard(GuardDouble):
    name = "faulty_guard"

    def check(self, order: OrderIntent, /, *, capital: float, config: Any) -> GuardResult:
        raise RuntimeError("Simulated internal guard crash!")


class RecordingExitStrategy:
    def __init__(self, close_reason: str | None = None) -> None:
        self.current_position: Any = object()
        self.close_reason = close_reason
        self.calls: list[tuple[str, float]] = []

    async def check_position(self, current_price: float) -> str | None:
        self.calls.append(("check_position", current_price))
        if self.close_reason:
            self.current_position = None
        return self.close_reason

    async def check_stop_loss(self, current_price: float) -> str | None:
        self.calls.append(("check_stop_loss", current_price))
        return self.close_reason

    async def check_take_profit(self, current_price: float) -> str | None:
        self.calls.append(("check_take_profit", current_price))
        return self.close_reason

    def take_local_exit_request(self) -> LocalExitRequest | None:

        return None

    def take_executor_side_exit_reason(self) -> str | None:

        return None


class LocalExitRequestStrategy(RecordingExitStrategy):
    def __init__(self, request: LocalExitRequest | None = None) -> None:
        super().__init__(close_reason=None)
        self._requests = [request] if request is not None else []
        self.request_reads = 0

    def take_local_exit_request(self) -> LocalExitRequest | None:

        self.request_reads += 1
        return self._requests.pop(0) if self._requests else None


class MonitorPersistence:
    def __init__(self, state: dict[str, Any] | None = None) -> None:
        self.state = dict(state or {})

    async def async_load_position_monitor_state(self) -> dict[str, Any]:
        return dict(self.state)

    async def async_save_position_monitor_state(self, state: dict[str, Any]) -> None:
        self.state = dict(state)

    async def async_clear_position_monitor_state(self) -> None:
        self.state = {}

    def clear_pending_exit_report(self) -> None:
        pass

    def load_trade_history(self) -> list[dict[str, Any]]:
        return []


async def noop_sleep(_seconds: float, respect_force_analysis: bool = True) -> bool:

    return False


def intent(position_size: float | None = 0.05, symbol: str = CONFIG_PAIR) -> OrderIntent:

    return OrderIntent(
        order_id="order-test",
        signal="BUY",
        direction="LONG",
        symbol=symbol,
        confidence="HIGH",
        current_price=100.0,
        stop_loss=95.0,
        take_profit=115.0,
        position_size=position_size,
    )


def guard_strategy(
    pipeline: GuardPipeline | None, **config_overrides: Any
) -> TradingStrategy:

    risk_manager = MagicMock()
    risk_manager.get_and_clear_frictions.return_value = []
    risk_manager.calculate_entry_parameters.return_value = SimpleNamespace(
        stop_loss=95.0,
        take_profit=115.0,
        size_pct=0.05,
        quantity=5.0,
        entry_fee=0.375,
        sl_distance_pct=0.05,
        tp_distance_pct=0.15,
        rr_ratio=3.0,
        quote_amount=500.0,
        entry_price=100.0,
        volatility_level="MEDIUM",
        regime_profile="neutral",
        model_stop_loss=None,
        model_take_profit=None,
        sl_source="unknown",
        tp_source="unknown",
        tp_cap=None,
    )
    brain = mock_brain()
    brain.get_dynamic_thresholds.return_value = {"rr_borderline_min": 1.5}
    statistics = mock_statistics()
    statistics.get_current_capital.return_value = CAPITAL
    return TradingStrategy(
        logger=null_logger(),
        persistence=mock_persistence(),
        brain_service=brain,
        statistics_service=statistics,
        memory_service=MagicMock(),
        risk_manager=risk_manager,
        config=make_config(
            **{
                "CRYPTO_PAIR": CONFIG_PAIR,
                "TIMEFRAME": "4h",
                "BOT_INTENT_JOURNAL_PATH": str(
                    Path(tempfile.mkdtemp()) / "bot_position_intents.jsonl"
                ),
                **config_overrides,
            }
        ),
        position_extractor=mock_extractor(),
        guard_pipeline=pipeline,
    )


async def open_position(
    strategy: TradingStrategy, position_size: float | None = 0.05
) -> Any:

    return await strategy._open_new_position(
        signal="BUY",
        confidence="HIGH",
        stop_loss=95.0,
        take_profit=115.0,
        position_size=position_size,
        current_price=100.0,
        symbol=CONFIG_PAIR,
        reasoning="test",
        market_conditions=make_market_conditions(),
    )


def long_position(stop_loss: float = 95.0, take_profit: float = 115.0) -> Position:

    return make_position(
        entry_price=100.0, stop_loss=stop_loss, take_profit=take_profit, direction="LONG"
    )


def short_position(stop_loss: float = 105.0, take_profit: float = 85.0) -> Position:

    return make_position(
        entry_price=100.0,
        stop_loss=stop_loss,
        take_profit=take_profit,
        direction="SHORT",
    )


def exit_config(
    stop_loss_type: str = "hard",
    take_profit_type: str = "hard",
    stop_loss_interval: str = "5m",
    take_profit_interval: str = "15m",
) -> SimpleNamespace:

    return SimpleNamespace(
        STOP_LOSS_TYPE=stop_loss_type,
        STOP_LOSS_CHECK_INTERVAL=stop_loss_interval,
        STOP_LOSS_CHECK_INTERVAL_SECONDS=300,
        TAKE_PROFIT_TYPE=take_profit_type,
        TAKE_PROFIT_CHECK_INTERVAL=take_profit_interval,
        TAKE_PROFIT_CHECK_INTERVAL_SECONDS=900,
        MAIN_CHANNEL_ID=123,
        PAPER_MODE=False,
    )


def exit_strategy(direction: str = "LONG", *, executor_api_enabled: bool = False) -> TradingStrategy:

    strategy = TradingStrategy.__new__(TradingStrategy)
    strategy.current_position = (
        long_position(stop_loss=95.0, take_profit=110.0)
        if direction == "LONG"
        else short_position(stop_loss=105.0, take_profit=90.0)
    )
    persistence = MagicMock()
    persistence.async_save_position = AsyncMock()
    persistence.async_save_trade_decision = AsyncMock()
    strategy.persistence = persistence
    strategy.close_position = AsyncMock()
    strategy.logger = null_logger()
    strategy._conditions = MarketConditionsExtractor(null_logger())
    strategy.statistics_service = MagicMock()
    strategy._state_divergence = None
    strategy._unconfirmed_intent_alert = None
    strategy._unconfirmed_intent_alert_at = None
    strategy._rejected_intent_alert = None
    strategy._local_exit_request = None
    strategy._pending_local_close_decision = None
    strategy._pending_local_update_decision = None
    strategy._tightening_policy = StopLossTighteningPolicy(profit_lock_enabled=False)
    strategy._position_transition_lock = None
    strategy._booked_exit_events = set()
    strategy._position_intent_ledger = None
    strategy.config = SimpleNamespace(
        EXECUTOR_API_ENABLED=executor_api_enabled,
        EXECUTOR_API_URL="http://127.0.0.1:9199/decision" if executor_api_enabled else "",
        BOT_INTENT_JOURNAL_PATH=str(
            Path(tempfile.mkdtemp()) / "bot_position_intents.jsonl"
        ),
    )
    return strategy


def monitor_context(
    state: dict[str, Any] | None = None,
    strategy: Any = None,
    notifier: Any = None,
    is_running: Callable[[], bool] | None = None,
    fetch_current_ticker: Any = None,
    interruptible_sleep: Any = None,
    manages_exits: Callable[[], bool] | None = None,
    reference_exits_enabled: Callable[[], bool] | None = None,
    reference_exit_check_seconds: float = 10.0,
    forward_local_close: Any = None,
    fetch_reference_take_profit: Any = None,
    latest_market_print: Any = None,
    on_position_closed: Any = None,
) -> SimpleNamespace:

    config = exit_config()
    persistence = MonitorPersistence(state)
    exit_monitor = ExitMonitor(config, "1h", 3600)
    trading_strategy = strategy or RecordingExitStrategy()
    monitor = PositionStatusMonitor(
        logger=null_logger(),
        config=config,
        persistence=persistence,
        trading_strategy=trading_strategy,
        exit_monitor=exit_monitor,
        notifier=notifier,
        active_tasks=set(),
        is_running=is_running or (lambda: False),
        fetch_current_ticker=fetch_current_ticker or AsyncMock(return_value=None),
        interruptible_sleep=interruptible_sleep or noop_sleep,
        get_symbol=lambda: CONFIG_PAIR,
        manages_exits=manages_exits,
        reference_exits_enabled=reference_exits_enabled,
        reference_exit_check_seconds=reference_exit_check_seconds,
        forward_local_close=forward_local_close,
        reference_take_profit_price=fetch_reference_take_profit,
        latest_market_print=latest_market_print,
        on_position_closed=on_position_closed,
    )
    return SimpleNamespace(
        config=config,
        exit_monitor=exit_monitor,
        persistence=persistence,
        trading_strategy=trading_strategy,
        position_monitor=monitor,
    )


def test_order_intent_rejects_from_the_initial_state() -> None:

    order = intent()

    assert order.transition_to(OrderLifecycle.REJECTED, reason="guard failed") is True
    assert order.state is OrderLifecycle.REJECTED


@pytest.mark.parametrize(
    ("guard_classes", "expected_names", "expected_passed", "expected_reasons"),
    [
        pytest.param(
            (PassingGuard, RejectingGuard),
            ["passing_guard", "rejecting_guard"],
            [True, False],
            ["passed", "blocked by test guard"],
            id="pass-then-reject",
        ),
        pytest.param(
            (RejectingGuard, PassingGuard),
            ["rejecting_guard"],
            [False],
            ["blocked by test guard"],
            id="reject-stops-the-pipeline",
        ),
        pytest.param(
            (PassingGuard, FaultyGuard),
            ["passing_guard", "faulty_guard"],
            [True, False],
            [
                "passed",
                (
                    "Guard 'faulty_guard' failed closed due to error: "
                    "Simulated internal guard crash!"
                ),
            ],
            id="fault-after-pass",
        ),
        pytest.param(
            (FaultyGuard, PassingGuard),
            ["faulty_guard"],
            [False],
            [
                (
                    "Guard 'faulty_guard' failed closed due to error: "
                    "Simulated internal guard crash!"
                )
            ],
            id="fault-stops-the-pipeline",
        ),
    ],
)
def test_guard_pipeline_stops_at_the_first_block(
    guard_classes: tuple[type, ...],
    expected_names: list[str],
    expected_passed: list[bool],
    expected_reasons: list[str],
) -> None:

    pipeline = GuardPipeline([guard_class() for guard_class in guard_classes])

    results = pipeline.evaluate(intent(), capital=CAPITAL, config=SimpleNamespace())

    assert [result.guard_name for result in results] == expected_names
    assert [result.passed for result in results] == expected_passed
    assert [result.reason for result in results] == expected_reasons


@pytest.mark.parametrize(
    ("configured_max", "requested", "expected_passed", "expected_reason", "valid_config"),
    [
        pytest.param(
            0.10,
            0.10,
            True,
            "Position size 10.0% within limit 10.0%",
            True,
            id="requested-exactly-at-the-cap",
        ),
        pytest.param(
            0.10,
            0.42,
            False,
            "Position size 42.0% exceeds maximum 10.0%",
            True,
            id="requested-above-the-cap",
        ),
        pytest.param(
            "0.10",
            0.05,
            True,
            "Position size 5.0% within limit 10.0%",
            True,
            id="cap-configured-as-text",
        ),
        pytest.param(
            0.10,
            None,
            True,
            "No position_size provided; RiskManager fallback sizing will apply",
            True,
            id="size-unset",
        ),
        pytest.param(
            0.10,
            0.0,
            False,
            "Entry position_size must be positive and finite",
            True,
            id="size-zero",
        ),
        pytest.param(
            0.10,
            float("inf"),
            False,
            "Entry position_size must be positive and finite",
            True,
            id="size-infinite",
        ),
        pytest.param(
            float("nan"),
            0.05,
            False,
            "Configured MAX_POSITION_SIZE must be a positive finite decimal",
            False,
            id="cap-not-finite",
        ),
        pytest.param(
            "not-a-number",
            0.05,
            False,
            "Configured MAX_POSITION_SIZE is not a valid number",
            False,
            id="cap-not-a-number",
        ),
    ],
)
def test_max_position_guard_cap_and_config_contract(
    configured_max: Any,
    requested: float | None,
    expected_passed: bool,
    expected_reason: str,
    valid_config: bool,
) -> None:

    result = MaxPositionSizeGuard().check(
        intent(position_size=requested),
        capital=CAPITAL,
        config=SimpleNamespace(MAX_POSITION_SIZE=configured_max),
    )

    assert result.passed is expected_passed
    assert result.reason == expected_reason
    if valid_config:
        assert result.metadata["max_size"] == float(configured_max)
    else:
        assert str(result.metadata["max_size"]) == str(configured_max)
    if "requested" in result.metadata:
        recorded = result.metadata["requested"]
        assert math.isfinite(recorded) == math.isfinite(requested)
        if math.isfinite(requested):
            assert recorded == pytest.approx(requested)
    else:
        assert sorted(result.metadata) == ["max_size"]


@pytest.mark.parametrize(
    ("symbol", "expected_passed", "expected_reason"),
    [
        pytest.param(
            "BTC/USDC",
            True,
            "Symbol 'BTC/USDC' matches configured trading pair",
            id="configured-pair",
        ),
        pytest.param(
            "btc/usdc",
            False,
            "Symbol 'btc/usdc' does not match configured trading pair 'BTC/USDC'",
            id="case-is-not-normalized",
        ),
        pytest.param(
            "BTC/USDT",
            False,
            "Symbol 'BTC/USDT' does not match configured trading pair 'BTC/USDC'",
            id="quote-currency-mismatch",
        ),
    ],
)
def test_configured_symbol_guard_rejects_any_other_pair(
    symbol: str, expected_passed: bool, expected_reason: str
) -> None:

    result = ConfiguredSymbolGuard().check(
        intent(symbol=symbol),
        capital=CAPITAL,
        config=SimpleNamespace(CRYPTO_PAIR=CONFIG_PAIR),
    )

    assert result.passed is expected_passed
    assert result.reason == expected_reason
    assert result.metadata == {"symbol": symbol, "configured_symbol": CONFIG_PAIR}


@pytest.mark.parametrize(
    ("guard_classes", "position_size", "expected_block_reason"),
    [
        pytest.param(
            (RejectingGuard,),
            0.05,
            "rejecting_guard: blocked by test guard",
            id="rejecting-guard",
        ),
        pytest.param(
            (ConfiguredSymbolGuard, MaxPositionSizeGuard),
            0.42,
            "max_position_size: Position size 42.0% exceeds maximum 10.0%",
            id="production-pipeline-over-cap",
        ),
    ],
)
async def test_strategy_pipeline_blocks_entry_and_skips_risk_sizing(
    guard_classes: tuple[type, ...], position_size: float, expected_block_reason: str
) -> None:

    strategy = guard_strategy(GuardPipeline([guard_class() for guard_class in guard_classes]))

    decision = await open_position(strategy, position_size=position_size)

    assert decision.action == "HOLD"
    assert decision.reasoning.endswith(f"rejected by guard pipeline: {expected_block_reason}")
    assert strategy.risk_manager.calculate_entry_parameters.call_count == 0
    assert strategy.persistence.async_save_position.await_count == 0
    assert strategy.current_position is None
    strategy.logger.warning.assert_called_once_with(
        "Order REJECTED by guard pipeline: %s", expected_block_reason
    )


async def test_strategy_executes_without_a_guard_pipeline() -> None:

    strategy = guard_strategy(None)

    decision = await open_position(strategy)

    assert decision.action == "BUY"
    assert decision.reasoning == "test"
    assert strategy.risk_manager.calculate_entry_parameters.call_count == 1
    assert strategy.persistence.async_save_position.await_count == 1
    assert strategy.current_position.size == pytest.approx(5.0)
    assert strategy.guard_pipeline is None


@pytest.mark.parametrize(
    ("tf_minutes", "expected_threshold"),
    [
        pytest.param(0, 0.25, id="zero-minutes"),
        pytest.param(59, 0.25, id="scalping-upper-edge"),
        pytest.param(60, 0.20, id="intraday-lower-edge"),
        pytest.param(240, 0.15, id="swing-lower-edge"),
        pytest.param(1440, 0.10, id="position-lower-edge"),
    ],
)
def test_base_threshold_buckets_at_the_exact_timeframe_edges(
    tf_minutes: int, expected_threshold: float
) -> None:

    assert StopLossTighteningPolicy().get_base_threshold(tf_minutes) == expected_threshold


def test_policy_thresholds_from_config_and_from_defaults() -> None:

    from_config = StopLossTighteningPolicy.from_config(
        make_config(
            SL_TIGHTENING_SCALPING=0.30,
            SL_TIGHTENING_INTRADAY=0.22,
            SL_TIGHTENING_SWING=0.18,
            SL_TIGHTENING_POSITION=0.12,
            SL_TIGHTENING_FLOOR=0.06,
            SL_TIGHTENING_CEILING=0.45,
            SL_TIGHTENING_MIN_SAMPLES=15,
        )
    )
    defaults = StopLossTighteningPolicy()

    assert (
        from_config._scalping,
        from_config._intraday,
        from_config._swing,
        from_config._position,
        from_config._floor,
        from_config._ceiling,
        from_config._min_brain_samples,
    ) == (0.30, 0.22, 0.18, 0.12, 0.06, 0.45, 15)
    assert (
        defaults._scalping,
        defaults._intraday,
        defaults._swing,
        defaults._position,
        defaults._floor,
        defaults._ceiling,
        defaults._min_brain_samples,
    ) == (0.25, 0.20, 0.15, 0.10, 0.05, 0.40, 10)


@pytest.mark.parametrize(
    ("position", "proposed_sl"),
    [
        pytest.param(long_position(stop_loss=95.0), 90.0, id="long-widening"),
        pytest.param(long_position(stop_loss=95.0), 95.0, id="long-unchanged"),
        pytest.param(short_position(stop_loss=105.0), 106.0, id="short-widening"),
    ],
)
def test_non_tightening_moves_are_allowed_without_progress(
    position: Position, proposed_sl: float
) -> None:

    result = StopLossTighteningPolicy(swing_threshold=0.15).evaluate_update(
        position, proposed_sl=proposed_sl, current_price=103.0, tf_minutes=240
    )

    assert result.is_tightening is False
    assert result.allowed is True
    assert result.price_progress == 0.0
    assert result.base_min_progress == 0.15
    assert result.effective_min_progress == 0.15
    assert result.source == "config"
    assert result.reason == "Not a tightening move — SL is widening or unchanged."


@pytest.mark.parametrize(
    ("position", "price", "expected_allowed", "expected_progress"),
    [
        pytest.param(long_position(), 101.0, False, 1 / 15, id="long-below-threshold"),
        pytest.param(long_position(), 102.25, True, 0.15, id="long-exactly-at-threshold"),
        pytest.param(short_position(), 97.76, False, 0.14933333333333298, id="short-below"),
        pytest.param(short_position(), 97.75, True, 0.15, id="short-exactly-at-threshold"),
    ],
)
def test_tightening_gate_at_the_exact_progress_threshold(
    position: Position,
    price: float,
    expected_allowed: bool,
    expected_progress: float,
) -> None:

    result = StopLossTighteningPolicy(swing_threshold=0.15).evaluate_update(
        position, proposed_sl=97.0 if position.direction == "LONG" else 103.0,
        current_price=price, tf_minutes=240,
    )

    assert result.is_tightening is True
    assert result.allowed is expected_allowed
    assert result.price_progress == pytest.approx(expected_progress)
    assert result.base_min_progress == 0.15
    assert result.effective_min_progress == 0.15
    assert result.source == "config"
    if expected_allowed:
        assert result.reason.endswith("(source: config). Tightening allowed.")
    else:
        assert result.reason.endswith("(source: config). Premature tightening rejected.")


@pytest.mark.parametrize(
    ("position", "inside_sl", "outside_sl"),
    [
        pytest.param(
            make_position(
                direction="SHORT", entry_price=58_473.79, stop_loss=60_400.0,
                take_profit=55_000.0, atr_at_entry=1_325.46,
            ),
            58_300.0,
            57_500.0,
            id="short-2026-11-21",
        ),
        pytest.param(long_position(take_profit=120.0), 100.2, 101.0, id="long"),
    ],
)
def test_a_stop_inside_the_entry_noise_buffer_is_refused(
    position: Position, inside_sl: float, outside_sl: float
) -> None:

    policy = StopLossTighteningPolicy(swing_threshold=0.15)
    price = 56_638.68 if position.direction == "SHORT" else 110.0

    inside = policy.evaluate_update(
        position, proposed_sl=inside_sl, current_price=price, tf_minutes=240
    )
    outside = policy.evaluate_update(
        position, proposed_sl=outside_sl, current_price=price, tf_minutes=240
    )

    assert inside.is_tightening is True
    assert inside.allowed is False
    assert "noise buffer" in inside.reason
    assert outside.allowed is True


def test_the_noise_buffer_is_capped_by_half_the_distance_to_the_target() -> None:

    policy = StopLossTighteningPolicy(swing_threshold=0.15)
    position = make_position(
        entry_price=100.0, stop_loss=95.0, take_profit=102.0, atr_at_entry=10.0
    )

    assert policy.entry_buffer(position) == pytest.approx(1.0)

    inside = policy.evaluate_update(
        position, proposed_sl=100.5, current_price=102.0, tf_minutes=240
    )
    outside = policy.evaluate_update(
        position, proposed_sl=101.5, current_price=102.0, tf_minutes=240
    )

    assert inside.allowed is False
    assert outside.allowed is True


def test_a_stop_on_the_losing_side_is_not_held_to_the_buffer() -> None:

    policy = StopLossTighteningPolicy(swing_threshold=0.15)
    position = make_position(
        direction="SHORT", entry_price=58_473.79, stop_loss=60_400.0,
        take_profit=55_000.0, atr_at_entry=1_325.46,
    )

    result = policy.evaluate_update(
        position, proposed_sl=59_000.0, current_price=56_638.68, tf_minutes=240
    )

    assert result.is_tightening is True
    assert result.allowed is True


@pytest.mark.parametrize(
    ("take_profit", "price", "expected_allowed", "expected_reason"),
    [
        pytest.param(
            115.0,
            0.0,
            False,
            "No valid current price — tightening rejected as a safety measure.",
            id="zero-price",
        ),
        pytest.param(
            115.0,
            None,
            False,
            "No valid current price — tightening rejected as a safety measure.",
            id="missing-price",
        ),
        pytest.param(
            115.0,
            float("inf"),
            True,
            "Price progress inf% >= required 15.0% (source: config). Tightening allowed.",
            id="infinite-price",
        ),
        pytest.param(
            100.0,
            102.0,
            False,
            "Cannot compute progress: entry equals take-profit.",
            id="flat-target",
        ),
    ],
)
def test_tightening_rejects_without_a_usable_price_or_distance(
    take_profit: float, price: float | None, expected_allowed: bool, expected_reason: str
) -> None:

    result = StopLossTighteningPolicy(swing_threshold=0.15).evaluate_update(
        long_position(take_profit=take_profit),
        proposed_sl=97.0,
        current_price=price,
        tf_minutes=240,
    )

    assert result.is_tightening is True
    assert result.allowed is expected_allowed
    assert result.reason == expected_reason


@pytest.mark.parametrize(
    ("brain_thresholds", "min_samples", "expected_source", "expected_effective", "allowed"),
    [
        pytest.param(
            {"sl_tightening": {"sample_count": 5, "effective_sample_count": 5, "learned_threshold": 0.35}},
            5,
            "brain",
            0.35,
            True,
            id="samples-exactly-at-minimum",
        ),
        pytest.param(
            {"sl_tightening": {"sample_count": 4, "effective_sample_count": 4, "learned_threshold": 0.35}},
            5,
            "config",
            0.50,
            False,
            id="samples-one-below-minimum",
        ),
        pytest.param(
            {"sl_tightening": {"sample_count": 20, "effective_sample_count": 20, "learned_threshold": 0.01}},
            5,
            "brain",
            0.05,
            True,
            id="learned-below-floor",
        ),
        pytest.param(
            {"sl_tightening": {"sample_count": 20, "effective_sample_count": 20, "learned_threshold": 0.99}},
            5,
            "brain",
            0.40,
            True,
            id="learned-above-ceiling",
        ),
        pytest.param(
            {"sl_tightening": {"sample_count": 20, "effective_sample_count": 20, "learned_threshold": "bad"}},
            5,
            "config",
            0.50,
            False,
            id="learned-not-numeric",
        ),
        pytest.param(
            {"rr_borderline_min": 1.5}, 5, "config", 0.50, False, id="no-sl-tightening-key"
        ),
        pytest.param(None, 5, "config", 0.50, False, id="no-brain-thresholds"),
    ],
)
def test_brain_threshold_needs_samples_and_clamps(
    brain_thresholds: dict[str, Any] | None,
    min_samples: int,
    expected_source: str,
    expected_effective: float,
    allowed: bool,
) -> None:

    policy = StopLossTighteningPolicy(
        swing_threshold=0.50, floor=0.05, ceiling=0.40, min_brain_samples=min_samples
    )

    result = policy.evaluate_update(
        long_position(take_profit=120.0),
        proposed_sl=97.0,
        current_price=108.0,
        tf_minutes=240,
        brain_thresholds=brain_thresholds,
    )

    assert result.source == expected_source
    assert result.effective_min_progress == pytest.approx(expected_effective)
    assert result.base_min_progress == 0.50
    assert result.price_progress == pytest.approx(0.4)
    assert result.allowed is allowed


@pytest.mark.parametrize(
    ("stop_loss_type", "stop_loss_interval", "take_profit_type", "take_profit_interval",
     "expected_error"),
    [
        pytest.param(
            "hard", "2h", "hard", "15m",
            "stop loss interval '2h' must not be greater than timeframe '1h'",
            id="stop-loss-interval-above-timeframe",
        ),
        pytest.param(
            "hard", "5m", "hard", "2h",
            "take profit interval '2h' must not be greater than timeframe '1h'",
            id="take-profit-interval-above-timeframe",
        ),
        pytest.param(
            "trailing", "5m", "hard", "15m",
            "Invalid stop loss type 'trailing'. Expected soft or hard.",
            id="unknown-stop-loss-type",
        ),
        pytest.param(
            "hard", "5m", "grid", "15m",
            "Invalid take profit type 'grid'. Expected soft or hard.",
            id="unknown-take-profit-type",
        ),
        pytest.param(
            "hard", "0m", "hard", "15m",
            "stop loss interval must be positive",
            id="zero-interval",
        ),
        pytest.param("hard", "1h", "hard", "15m", None, id="interval-at-timeframe"),
    ],
)
def test_exit_monitor_validates_type_and_interval(
    stop_loss_type: str,
    stop_loss_interval: str,
    take_profit_type: str,
    take_profit_interval: str,
    expected_error: str | None,
) -> None:

    monitor = ExitMonitor(
        exit_config(stop_loss_type, take_profit_type, stop_loss_interval, take_profit_interval),
        "1h",
        3600,
    )

    if expected_error is None:
        assert monitor.validate() is None
        assert monitor.exit_type(ExitMonitor.STOP_LOSS) == "hard"
        return

    with pytest.raises(ValueError) as excinfo:
        monitor.validate()

    assert str(excinfo.value) == expected_error


@pytest.mark.parametrize(
    ("state", "expected_due"),
    [
        pytest.param(
            {
                "last_stop_loss_check_at": (NOW - timedelta(seconds=299)).isoformat(),
                "last_take_profit_check_at": NOW.isoformat(),
            },
            [],
            id="one-second-short-of-the-interval",
        ),
        pytest.param(
            {
                "last_stop_loss_check_at": (NOW - timedelta(seconds=300)).isoformat(),
                "last_take_profit_check_at": NOW.isoformat(),
            },
            ["stop_loss"],
            id="exactly-at-the-interval",
        ),
        pytest.param(
            {
                "last_stop_loss_check_at": NOW.isoformat(),
                "last_take_profit_check_at": (NOW - timedelta(seconds=900)).isoformat(),
            },
            ["take_profit"],
            id="take-profit-exactly-at-its-interval",
        ),
        pytest.param({}, ["stop_loss", "take_profit"], id="no-persisted-timestamps"),
        pytest.param(
            {"last_stop_loss_check_at": "yesterday", "last_take_profit_check_at": "yesterday"},
            ["stop_loss", "take_profit"],
            id="unreadable-timestamps",
        ),
        pytest.param(
            {"last_take_profit_check_at": "2026-04-30T12:00:00"},
            ["stop_loss"],
            id="naive-timestamp-is-fresh-in-utc",
        ),
    ],
)
def test_hard_exits_are_due_at_the_exact_interval_boundary(
    state: dict[str, Any], expected_due: list[str]
) -> None:

    monitor = ExitMonitor(exit_config(), "1h", 3600)

    assert monitor.due_hard_exits(NOW, state) == expected_due
    assert monitor.is_due("stop_loss", NOW, state) is ("stop_loss" in expected_due)


@pytest.mark.parametrize(
    ("stop_loss_type", "take_profit_type", "expected_status_seconds", "expected_due"),
    [
        pytest.param("soft", "soft", 3600, [], id="all-soft-uses-the-default-cadence"),
        pytest.param("soft", "hard", 900, ["take_profit"], id="take-profit-hard-only"),
        pytest.param("hard", "soft", 300, ["stop_loss"], id="stop-loss-hard-only"),
    ],
)
def test_soft_exits_are_never_due_and_hard_ones_set_the_status_cadence(
    stop_loss_type: str,
    take_profit_type: str,
    expected_status_seconds: int,
    expected_due: list[str],
) -> None:

    config = exit_config(stop_loss_type, take_profit_type)
    monitor = ExitMonitor(config, "1h", 3600)
    state = {
        "last_status_sent_at": NOW.isoformat(),
        "last_stop_loss_check_at": (NOW - timedelta(minutes=5)).isoformat(),
        "last_take_profit_check_at": (NOW - timedelta(minutes=15)).isoformat(),
    }

    assert monitor.status_interval_seconds() == expected_status_seconds
    assert monitor.due_hard_exits(NOW, state) == expected_due
    assert monitor.is_status_due(NOW, state) is False


@pytest.mark.parametrize(
    ("state", "expected_delay"),
    [
        pytest.param(
            {
                "last_status_sent_at": (NOW - timedelta(minutes=2)).isoformat(),
                "last_stop_loss_check_at": (NOW - timedelta(minutes=2)).isoformat(),
                "last_take_profit_check_at": (NOW - timedelta(minutes=2)).isoformat(),
            },
            180.0,
            id="shortest-of-status-and-exits",
        ),
        pytest.param({}, 0.0, id="nothing-recorded-yet"),
    ],
)
def test_seconds_until_next_tick_uses_the_shortest_delay(
    state: dict[str, Any], expected_delay: float
) -> None:

    monitor = ExitMonitor(exit_config(), "1h", 3600)

    assert monitor.seconds_until_next_tick(state, NOW) == expected_delay


@pytest.mark.parametrize(
    ("state", "price", "expected_calls", "expected_stamps"),
    [
        pytest.param(
            {
                "last_stop_loss_check_at": NOW.isoformat(),
                "last_take_profit_check_at": (NOW - timedelta(minutes=15)).isoformat(),
            },
            100.0,
            [("check_take_profit", 100.0)],
            {"last_take_profit_check_at": NOW},
            id="take-profit-only",
        ),
        pytest.param(
            {
                "last_stop_loss_check_at": NOW.isoformat(),
                "last_take_profit_check_at": NOW.isoformat(),
            },
            100.0,
            [],
            {},
            id="nothing-due",
        ),
        pytest.param(
            {
                "last_stop_loss_check_at": (NOW - timedelta(minutes=5)).isoformat(),
                "last_take_profit_check_at": (NOW - timedelta(minutes=15)).isoformat(),
            },
            None,
            [],
            {},
            id="no-price",
        ),
    ],
)
async def test_hard_exit_routing_selects_only_the_due_side(
    state: dict[str, Any],
    price: float | None,
    expected_calls: list[tuple[str, float]],
    expected_stamps: dict[str, datetime],
) -> None:

    strategy = RecordingExitStrategy()
    monitor = ExitMonitor(exit_config(), "1h", 3600)

    close_reason, timestamps = await monitor.check_hard_exits(
        strategy, price, NOW, state, asyncio.Lock()
    )

    assert close_reason is None
    assert strategy.calls == expected_calls
    assert timestamps == expected_stamps


@pytest.mark.parametrize(
    ("state", "price", "close_reason", "expected_reason", "expected_keys"),
    [
        pytest.param(
            {
                "last_stop_loss_check_at": (NOW - timedelta(minutes=5)).isoformat(),
                "last_take_profit_check_at": (NOW - timedelta(minutes=10)).isoformat(),
            },
            100.0,
            None,
            None,
            ["last_stop_loss_check_at"],
            id="stop-loss-due-only",
        ),
        pytest.param(
            {
                "last_stop_loss_check_at": (NOW - timedelta(minutes=5)).isoformat(),
                "last_take_profit_check_at": (NOW - timedelta(minutes=15)).isoformat(),
            },
            100.0,
            None,
            None,
            ["last_stop_loss_check_at", "last_take_profit_check_at"],
            id="both-exits-due",
        ),
        pytest.param(
            {
                "last_stop_loss_check_at": (NOW - timedelta(minutes=5)).isoformat(),
                "last_take_profit_check_at": (NOW - timedelta(minutes=15)).isoformat(),
            },
            94.0,
            "stop_loss",
            "stop_loss",
            ["last_stop_loss_check_at", "last_take_profit_check_at"],
            id="both-due-and-the-position-closes",
        ),
        pytest.param(
            {
                "last_stop_loss_check_at": (NOW - timedelta(minutes=5)).isoformat(),
                "last_take_profit_check_at": (NOW - timedelta(minutes=15)).isoformat(),
            },
            None,
            None,
            None,
            [],
            id="no-price-does-not-fake-the-check-timestamp",
        ),
    ],
)
async def test_position_monitor_persists_due_exit_timestamps(
    state: dict[str, Any],
    price: float | None,
    close_reason: str | None,
    expected_reason: str | None,
    expected_keys: list[str],
) -> None:

    strategy = RecordingExitStrategy(close_reason=close_reason) if close_reason else None
    context = monitor_context(state=state, strategy=strategy)

    reason = await context.position_monitor.run_hard_exit_checks(price, NOW, state)

    assert reason == expected_reason
    stamps = {
        key: value
        for key, value in context.persistence.state.items()
        if key.startswith("last_")
    }
    assert stamps == {
        key: (NOW.isoformat() if key in expected_keys else value)
        for key, value in state.items()
    }
    if expected_keys:
        assert context.persistence.state["symbol"] == CONFIG_PAIR
        assert context.persistence.state["stop_loss_type"] == "hard"
        assert context.persistence.state["take_profit_check_interval"] == "15m"
    else:
        assert context.persistence.state == state


async def test_missing_price_does_not_stamp_due_exits_and_retries_within_a_short_bound() -> None:
    state = {
        "last_stop_loss_check_at": (NOW - timedelta(minutes=5)).isoformat(),
        "last_take_profit_check_at": (NOW - timedelta(minutes=15)).isoformat(),
    }
    context = monitor_context(state=state, strategy=RecordingExitStrategy())

    reason = await context.position_monitor.run_hard_exit_checks(None, NOW, state)

    assert reason is None
    assert context.persistence.state["last_stop_loss_check_at"] == state["last_stop_loss_check_at"]
    assert context.persistence.state["last_take_profit_check_at"] == state["last_take_profit_check_at"]
    assert context.position_monitor.seconds_until_hard_exit_retry(NOW) == pytest.approx(
        HARD_EXIT_MISSING_PRICE_RETRY_SECONDS
    )

    await context.position_monitor.run_hard_exit_checks(None, NOW + timedelta(seconds=2), state)

    assert context.position_monitor.seconds_until_hard_exit_retry(
        NOW + timedelta(seconds=2)
    ) == pytest.approx(HARD_EXIT_MISSING_PRICE_RETRY_SECONDS)


async def test_position_status_loop_retries_missing_price_without_a_busy_loop() -> None:
    started = datetime.now(timezone.utc)
    state = {
        "last_status_sent_at": (started - timedelta(minutes=1)).isoformat(),
        "last_stop_loss_check_at": (started - timedelta(minutes=5)).isoformat(),
        "last_take_profit_check_at": (started - timedelta(minutes=2)).isoformat(),
    }
    strategy = RecordingExitStrategy()
    sleep_calls: list[tuple[float, bool]] = []
    loop_checks = {"count": 0}

    def is_running() -> bool:
        loop_checks["count"] += 1
        return loop_checks["count"] <= 3

    async def fake_sleep(seconds: float, respect_force_analysis: bool = True) -> bool:
        sleep_calls.append((seconds, respect_force_analysis))
        return False

    context = monitor_context(
        state=state,
        strategy=strategy,
        is_running=is_running,
        fetch_current_ticker=AsyncMock(return_value=None),
        interruptible_sleep=fake_sleep,
    )

    await context.position_monitor._loop()

    assert len(sleep_calls) == 1
    assert 0 < sleep_calls[0][0] <= HARD_EXIT_MISSING_PRICE_RETRY_SECONDS
    assert sleep_calls[0][1] is False
    assert strategy.calls == []
    assert context.persistence.state["last_stop_loss_check_at"] == state["last_stop_loss_check_at"]
    assert context.persistence.state["last_take_profit_check_at"] == state["last_take_profit_check_at"]


async def test_executor_owned_exits_skip_local_hard_close_but_keep_cadence() -> None:

    state = {
        "last_stop_loss_check_at": (NOW - timedelta(minutes=30)).isoformat(),
        "last_take_profit_check_at": (NOW - timedelta(minutes=30)).isoformat(),
    }
    strategy = RecordingExitStrategy(close_reason="stop_loss")
    context = monitor_context(state=state, strategy=strategy, manages_exits=lambda: False)

    reason = await context.position_monitor.run_hard_exit_checks(95.0, NOW, state)

    assert reason is None
    assert strategy.calls == []
    assert strategy.current_position is not None
    assert context.persistence.state["last_stop_loss_check_at"] == NOW.isoformat()
    assert context.persistence.state["last_take_profit_check_at"] == NOW.isoformat()


async def test_executor_owned_exits_skip_local_soft_close() -> None:

    strategy = RecordingExitStrategy(close_reason="stop_loss")
    context = monitor_context(strategy=strategy, manages_exits=lambda: False)

    await context.position_monitor.check_soft_exit_status(95.0, is_candle_close=True)

    assert strategy.calls == []
    assert strategy.current_position is not None


async def test_bot_owned_exits_still_close_locally_when_executor_is_disabled() -> None:

    state = {
        "last_stop_loss_check_at": (NOW - timedelta(minutes=30)).isoformat(),
        "last_take_profit_check_at": (NOW - timedelta(minutes=30)).isoformat(),
    }
    strategy = RecordingExitStrategy(close_reason="stop_loss")
    context = monitor_context(state=state, strategy=strategy, manages_exits=lambda: True)

    reason = await context.position_monitor.run_hard_exit_checks(95.0, NOW, state)

    assert reason == "stop_loss"
    assert strategy.current_position is None


async def test_local_exit_condition_alerts_and_keeps_the_position(
) -> None:

    state = {
        "last_stop_loss_check_at": (NOW - timedelta(minutes=30)).isoformat(),
        "last_take_profit_check_at": (NOW - timedelta(minutes=30)).isoformat(),
    }
    request = LocalExitRequest(
        reason="stop_loss",
        observed_price=95.0,
        state="unknown",
        intent_key="close:BTC/USDC|2026-04-30T12:00:00+00:00",
        order_id=None,
        detail="the local exit condition stop_loss — no fill evidence",
    )
    strategy = LocalExitRequestStrategy(request)
    notifier = MagicMock()
    notifier.send_message = AsyncMock()
    context = monitor_context(state=state, strategy=strategy, notifier=notifier)
    context.position_monitor.handle_position_closed = AsyncMock()

    reason = await context.position_monitor.run_hard_exit_checks(95.0, NOW, state)

    assert reason is None
    assert strategy.current_position is not None, "the local position must survive"
    context.position_monitor.handle_position_closed.assert_not_awaited()
    notifier.send_message.assert_awaited_once()
    assert "unknown" in notifier.send_message.await_args.args[0]
    assert context.position_monitor.logger.critical.called

    assert strategy.take_local_exit_request() is None
    assert strategy.request_reads == 2


async def test_position_status_loop_waits_then_runs_due_checks_and_status() -> None:

    started = datetime.now(timezone.utc)
    state = {
        "last_status_sent_at": (started - timedelta(minutes=2)).isoformat(),
        "last_stop_loss_check_at": (started - timedelta(minutes=2)).isoformat(),
        "last_take_profit_check_at": (started - timedelta(minutes=2)).isoformat(),
    }
    strategy = MagicMock()
    strategy.current_position = long_position(stop_loss=95.0, take_profit=110.0)
    strategy.check_stop_loss = AsyncMock(return_value=None)
    strategy.check_take_profit = AsyncMock(return_value=None)
    notifier = MagicMock()
    notifier.send_position_status = AsyncMock()
    loop_checks = {"count": 0}
    sleep_calls: list[tuple[float, bool]] = []
    written: dict[str, str] = {}

    def is_running() -> bool:
        loop_checks["count"] += 1
        return loop_checks["count"] <= 2

    async def fake_sleep(seconds: float, respect_force_analysis: bool = True) -> bool:
        sleep_calls.append((seconds, respect_force_analysis))
        due_time = datetime.now(timezone.utc)
        context.persistence.state.update(
            {
                "last_status_sent_at": (due_time - timedelta(minutes=5, seconds=1)).isoformat(),
                "last_stop_loss_check_at": (
                    due_time - timedelta(minutes=5, seconds=1)
                ).isoformat(),
                "last_take_profit_check_at": (due_time - timedelta(minutes=2)).isoformat(),
            }
        )
        written["take_profit"] = context.persistence.state["last_take_profit_check_at"]
        return False

    context = monitor_context(
        state=state,
        strategy=strategy,
        notifier=notifier,
        is_running=is_running,
        fetch_current_ticker=AsyncMock(return_value={"last": 100.0}),
        interruptible_sleep=fake_sleep,
    )

    await context.position_monitor._loop()

    assert len(sleep_calls) == 1
    assert 170 <= sleep_calls[0][0] <= 190
    assert sleep_calls[0][1] is False
    strategy.check_stop_loss.assert_awaited_once_with(100.0)
    strategy.check_take_profit.assert_not_called()
    notifier.send_position_status.assert_awaited_once_with(
        position=strategy.current_position,
        current_price=100.0,
        channel_id=123,
        verification="unverified",
        verified_at=None,
        verification_detail="no exchange verification performed yet",
    )
    assert context.persistence.state["last_stop_loss_check_at"] != state["last_stop_loss_check_at"]
    assert context.persistence.state["last_status_sent_at"] != state["last_status_sent_at"]
    assert context.persistence.state["last_take_profit_check_at"] == written["take_profit"]


@pytest.mark.parametrize(
    ("method", "direction", "price", "expected_reason"),
    [
        pytest.param(
            TradingStrategy.check_stop_loss, "LONG", 111.0, None, id="long-stop-not-hit"
        ),
        pytest.param(
            TradingStrategy.check_stop_loss, "LONG", 94.0, "stop_loss", id="long-stop-hit"
        ),
        pytest.param(
            TradingStrategy.check_take_profit, "LONG", 94.0, None, id="long-target-not-hit"
        ),
        pytest.param(
            TradingStrategy.check_take_profit,
            "LONG",
            111.0,
            "take_profit",
            id="long-target-hit",
        ),
        pytest.param(
            TradingStrategy.check_stop_loss, "SHORT", 106.0, "stop_loss", id="short-stop-hit"
        ),
        pytest.param(
            TradingStrategy.check_take_profit,
            "SHORT",
            89.0,
            "take_profit",
            id="short-target-hit",
        ),
    ],
)
async def test_stop_loss_and_take_profit_checks_are_side_specific(
    method: Any, direction: str, price: float, expected_reason: str | None
) -> None:

    strategy = exit_strategy(direction)

    reason = await method(strategy, price)

    if expected_reason is None:
        assert reason is None, "a bracket that was not reached must not request a close"
        assert strategy.close_position.await_count == 0
        assert strategy.persistence.async_save_position.await_count == 1
        assert strategy.take_local_exit_request() is None
        return

    assert reason == expected_reason
    assert strategy.close_position.await_count == 1, "paper mode books the exit"
    assert strategy.take_local_exit_request() is None


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        pytest.param(
            {
                "signal": "BUY",
                "confidence": "HIGH",
                "entry_price": float("nan"),
                "stop_loss": float("inf"),
                "take_profit": "not_a_number",
                "position_size": float("-inf"),
                "reasoning": "Corrupted text test",
            },
            ("BUY", "MEDIUM", None, None, None, "Corrupted text test"),
            id="nan-inf-and-text",
        ),
        pytest.param(
            {"signal": "BUY", "confidence": 82, "stop_loss": None, "take_profit": None,
             "position_size": None},
            ("BUY", "HIGH", None, None, None, ""),
            id="null-levels",
        ),
        pytest.param(
            {"signal": "BUY", "confidence": float("nan"), "stop_loss": 95.0,
             "position_size": 0.05},
            ("BUY", "MEDIUM", 95.0, None, 0.05, ""),
            id="nan-confidence",
        ),
        pytest.param(
            {"signal": "SELL", "confidence": "LOW", "stop_loss": float("inf"),
             "take_profit": -float("inf"), "position_size": 0.05},
            ("SELL", "MEDIUM", None, None, 0.05, ""),
            id="infinite-levels",
        ),
        pytest.param(
            {"stop_loss": 95.0},
            ("HOLD", "MEDIUM", 95.0, None, None, ""),
            id="signal-missing",
        ),
    ],
)
def test_corrupted_numeric_payload_normalizes_to_none(
    payload: dict[str, Any], expected: tuple[Any, ...]
) -> None:

    raw = f"```json\n{json.dumps({'analysis': payload})}\n```"
    analysis = PARSER.parse_ai_response(raw)["analysis"]

    assert EXTRACTOR.extract_trading_info(analysis) == expected


class TestRealMarketExitCheck:
    def _monitor(self, **kwargs: Any) -> SimpleNamespace:
        kwargs.setdefault("reference_exits_enabled", lambda: True)
        kwargs.setdefault("strategy", exit_strategy(executor_api_enabled=True))
        return monitor_context(**kwargs)

    def test_the_cadence_is_infinite_when_the_check_is_off(self) -> None:
        ctx = monitor_context(reference_exit_check_seconds=0.0)
        assert math.isinf(ctx.position_monitor.seconds_until_next_reference_check(NOW))

    async def test_a_zero_interval_disables_the_check_even_when_the_loop_wakes_elsewhere(self) -> None:
        strategy = exit_strategy(executor_api_enabled=True)
        strategy.current_position = long_position(stop_loss=83_100.0, take_profit=86_000.0)
        strategy.check_reference_exit = AsyncMock()
        provider = AsyncMock(return_value=86_010.0)
        ctx = self._monitor(
            strategy=strategy,
            reference_exit_check_seconds=0.0,
            fetch_reference_take_profit=provider,
        )

        await ctx.position_monitor.check_reference_exits(86_010.0)

        strategy.check_reference_exit.assert_not_awaited()
        provider.assert_not_awaited()

    def test_the_cadence_is_infinite_without_a_live_executor(self) -> None:
        ctx = monitor_context(reference_exits_enabled=lambda: False)
        monitor = ctx.position_monitor
        assert math.isinf(monitor.seconds_until_next_reference_check(NOW))
        assert monitor.reference_exit_check_seconds == 10.0

    def test_the_first_check_is_due_immediately_then_waits_its_interval(self) -> None:
        ctx = self._monitor()
        monitor = ctx.position_monitor
        assert monitor.seconds_until_next_reference_check(NOW) == 0.0
        monitor._last_reference_check_at = NOW
        assert monitor.seconds_until_next_reference_check(NOW) == pytest.approx(10.0)
        later = NOW + timedelta(seconds=12)
        assert monitor.seconds_until_next_reference_check(later) == 0.0

    async def test_the_incident_scenario_does_not_close_the_position(self) -> None:

        strategy = exit_strategy(executor_api_enabled=True)
        strategy.current_position = long_position(stop_loss=83_100.0, take_profit=86_000.0)
        forward = AsyncMock(return_value="pending")
        ctx = self._monitor(strategy=strategy, forward_local_close=forward)

        await ctx.position_monitor.check_reference_exits(84_037.19)

        assert forward.await_count == 0
        assert strategy._local_exit_request is None
        assert strategy._pending_local_close_decision is None
        assert strategy.current_position is not None

    async def test_a_real_price_at_the_stop_requests_a_close_and_forwards_it(self) -> None:
        strategy = exit_strategy(executor_api_enabled=True)
        strategy.current_position = long_position(stop_loss=83_100.0, take_profit=86_000.0)
        forward = AsyncMock(return_value="pending")
        ctx = self._monitor(strategy=strategy, forward_local_close=forward)

        await ctx.position_monitor.check_reference_exits(83_050.0)

        assert forward.await_count == 1
        recommendation = strategy.take_pending_local_close_decision()
        assert recommendation is not None
        assert recommendation.action == "CLOSE"
        assert strategy.current_position is not None
        assert strategy.close_position.await_count == 0

    async def test_a_forward_that_books_the_close_alerts_nothing_afterwards(self) -> None:
        strategy = exit_strategy(executor_api_enabled=True)
        strategy.current_position = long_position(stop_loss=83_100.0, take_profit=86_000.0)

        async def forward_and_settle() -> str:
            strategy.current_position = None
            return "confirmed"

        notifier = MagicMock()
        notifier.send_message = AsyncMock()
        ctx = self._monitor(
            strategy=strategy, forward_local_close=forward_and_settle, notifier=notifier
        )

        await ctx.position_monitor.check_reference_exits(83_050.0)

        ctx.position_monitor.logger.critical.assert_not_called()
        notifier.send_message.assert_not_awaited()

    async def test_a_real_price_at_the_target_requests_a_close_too(self) -> None:
        strategy = exit_strategy(executor_api_enabled=True)
        strategy.current_position = long_position(stop_loss=83_100.0, take_profit=86_000.0)
        forward = AsyncMock(return_value="pending")
        notifier = MagicMock()
        notifier.send_message = AsyncMock()
        ctx = self._monitor(strategy=strategy, forward_local_close=forward, notifier=notifier)

        await ctx.position_monitor.check_reference_exits(86_010.0)

        assert forward.await_count == 1
        message = notifier.send_message.await_args.args[0]
        assert "take_profit" in message
        recommendation = strategy.take_pending_local_close_decision()
        assert recommendation is not None and recommendation.action == "CLOSE"

    async def test_a_short_position_is_closed_when_the_real_price_rises(self) -> None:
        strategy = exit_strategy(direction="SHORT", executor_api_enabled=True)
        strategy.current_position = short_position(stop_loss=105.0, take_profit=85.0)
        forward = AsyncMock(return_value="pending")
        ctx = self._monitor(strategy=strategy, forward_local_close=forward)

        await ctx.position_monitor.check_reference_exits(105.5)

        assert forward.await_count == 1

    async def test_nothing_runs_without_a_live_executor(self) -> None:
        strategy = exit_strategy(executor_api_enabled=True)
        strategy.current_position = long_position(stop_loss=83_100.0)
        strategy.check_reference_exit = AsyncMock()
        forward = AsyncMock(return_value="pending")
        ctx = self._monitor(strategy=strategy, forward_local_close=forward,
                            reference_exits_enabled=lambda: False)

        await ctx.position_monitor.check_reference_exits(80_000.0)

        strategy.check_reference_exit.assert_not_awaited()
        assert forward.await_count == 0

    async def test_without_a_price_nothing_is_evaluated_and_the_alert_is_paced(self) -> None:
        strategy = exit_strategy(executor_api_enabled=True)
        strategy.current_position = long_position(stop_loss=83_100.0)
        strategy.check_reference_exit = AsyncMock()
        ctx = self._monitor(strategy=strategy)

        await ctx.position_monitor.check_reference_exits(None)
        await ctx.position_monitor.check_reference_exits(None)

        strategy.check_reference_exit.assert_not_awaited()
        first = ctx.position_monitor._last_reference_missing_alert_at
        assert first is not None
        assert ctx.position_monitor._last_reference_check_at is not None

    async def test_repeated_hits_retry_the_forward_but_alert_only_once(self) -> None:
        strategy = exit_strategy(executor_api_enabled=True)
        strategy.current_position = long_position(stop_loss=83_100.0)
        forward = AsyncMock(return_value="pending")
        notifier = MagicMock()
        notifier.send_message = AsyncMock()
        ctx = self._monitor(strategy=strategy, forward_local_close=forward, notifier=notifier)
        monitor = ctx.position_monitor

        await monitor.check_reference_exits(80_000.0)
        await monitor.check_reference_exits(79_000.0)
        assert forward.await_count == 1
        assert notifier.send_message.await_count == 1

        monitor._last_reference_forward_at = datetime.now(timezone.utc) - timedelta(seconds=61)
        await monitor.check_reference_exits(78_000.0)

        assert forward.await_count == 2
        assert notifier.send_message.await_count == 1

    async def test_a_new_position_reports_again(self) -> None:
        strategy = exit_strategy(executor_api_enabled=True)
        strategy.current_position = long_position(stop_loss=83_100.0)
        notifier = MagicMock()
        notifier.send_message = AsyncMock()
        ctx = self._monitor(strategy=strategy, notifier=notifier)
        monitor = ctx.position_monitor

        await monitor.check_reference_exits(80_000.0)
        strategy.current_position = make_position(
            entry_price=82_000.0, stop_loss=81_000.0, take_profit=90_000.0,
            direction="LONG",
            entry_time=datetime(2026, 10, 22, 6, 0, tzinfo=timezone.utc),
        )
        monitor._last_reference_forward_at = None
        await monitor.check_reference_exits(80_500.0)

        assert notifier.send_message.await_count == 2

    async def test_a_failing_forward_is_reported_not_swallowed(self) -> None:
        strategy = exit_strategy(executor_api_enabled=True)
        strategy.current_position = long_position(stop_loss=83_100.0)
        forward = AsyncMock(side_effect=RuntimeError("executor down"))
        ctx = self._monitor(strategy=strategy, forward_local_close=forward)

        await ctx.position_monitor.check_reference_exits(80_000.0)

        assert forward.await_count == 1
        assert strategy.current_position is not None
        assert strategy.close_position.await_count == 0

    async def test_virtual_take_profit_uses_the_strict_print_not_the_ticker(self) -> None:
        strategy = exit_strategy(executor_api_enabled=True)
        strategy.current_position = long_position(stop_loss=83_100.0, take_profit=86_000.0)
        forward = AsyncMock(return_value="pending")
        provider = AsyncMock(return_value=86_010.0)
        ctx = self._monitor(
            strategy=strategy,
            forward_local_close=forward,
            fetch_reference_take_profit=provider,
        )

        await ctx.position_monitor.check_reference_exits(84_000.0, virtual_take_profit=True)

        provider.assert_awaited_once_with()
        assert forward.await_count == 1
        recommendation = strategy.take_pending_local_close_decision()
        assert recommendation is not None and recommendation.action == "CLOSE"

    async def test_virtual_take_profit_without_a_fresh_print_skips_the_target(self) -> None:
        strategy = exit_strategy(executor_api_enabled=True)
        strategy.current_position = long_position(stop_loss=83_100.0, take_profit=86_000.0)
        forward = AsyncMock(return_value="pending")
        provider = AsyncMock(return_value=None)
        ctx = self._monitor(
            strategy=strategy,
            forward_local_close=forward,
            fetch_reference_take_profit=provider,
        )

        await ctx.position_monitor.check_reference_exits(86_010.0, virtual_take_profit=True)
        assert forward.await_count == 0
        assert strategy.current_position is not None

        await ctx.position_monitor.check_reference_exits(83_050.0, virtual_take_profit=True)
        assert forward.await_count == 1

    async def test_legacy_reference_check_does_not_probe_the_strict_source(self) -> None:
        strategy = exit_strategy(executor_api_enabled=True)
        strategy.current_position = long_position(stop_loss=83_100.0, take_profit=86_000.0)
        forward = AsyncMock(return_value="pending")
        provider = AsyncMock(return_value=86_010.0)
        ctx = self._monitor(
            strategy=strategy,
            forward_local_close=forward,
            fetch_reference_take_profit=provider,
        )

        await ctx.position_monitor.check_reference_exits(86_010.0)

        provider.assert_not_awaited()
        assert forward.await_count == 1

    async def test_an_unknown_protection_mode_never_uses_the_legacy_ticker_target(self) -> None:
        strategy = exit_strategy(executor_api_enabled=True)
        strategy.current_position = long_position(stop_loss=83_100.0, take_profit=86_000.0)
        forward = AsyncMock(return_value="pending")
        provider = AsyncMock(return_value=86_010.0)
        ctx = self._monitor(
            strategy=strategy,
            forward_local_close=forward,
            fetch_reference_take_profit=provider,
        )

        await ctx.position_monitor.check_reference_exits(86_010.0, virtual_take_profit=None)

        provider.assert_not_awaited()
        assert forward.await_count == 0
        assert strategy.current_position is not None

    def test_a_known_mode_survives_a_failed_sync_for_the_same_position(self) -> None:
        strategy = exit_strategy(executor_api_enabled=True)
        strategy.current_position = long_position(stop_loss=83_100.0, take_profit=86_000.0)
        monitor = self._monitor(strategy=strategy).position_monitor
        outcome = SimpleNamespace(
            snapshot_token=strategy.position_snapshot_token(),
            virtual_take_profit=True,
        )

        assert monitor._resolved_virtual_mode(outcome) is True
        assert monitor._resolved_virtual_mode(None) is True

        strategy.current_position = make_position(
            entry_price=100.0, stop_loss=95.0, take_profit=115.0, direction="LONG",
            entry_time=datetime(2026, 10, 1, tzinfo=timezone.utc),
        )
        assert monitor._resolved_virtual_mode(None) is None


class TestUnconfirmedIntentAlertLifetime:
    @staticmethod
    def _strategy_with_close_intent(*, landed: bool) -> tuple[TradingStrategy, str]:
        strategy = exit_strategy(executor_api_enabled=True)
        key = strategy.intent_identity(INTENT_ACTION_CLOSE, "BTC/USDC", position_id="pos-1")
        strategy.register_position_intent(
            INTENT_ACTION_CLOSE, "BTC/USDC", order_id="close-1", position_id="pos-1")
        if landed:
            strategy.confirm_position_intent(
                key, source="executor_verdict_journal", detail="executor receipt")
        return strategy, key

    def test_a_confirmed_intent_drops_its_alert(self) -> None:
        strategy, key = self._strategy_with_close_intent(landed=True)
        strategy._raise_unconfirmed_intent_alert(
            "the local exit condition take_profit triggered at price 79,882.79", key)

        assert strategy.take_unconfirmed_intent_alert() is None
        assert strategy.unconfirmed_intent_alert_captured_at() is None

    def test_a_pending_intent_still_reports_its_alert(self) -> None:
        strategy, key = self._strategy_with_close_intent(landed=False)
        strategy._raise_unconfirmed_intent_alert(
            "the local exit condition take_profit triggered at price 79,882.79", key)

        assert "79,882.79" in strategy.take_unconfirmed_intent_alert()
        assert strategy.unconfirmed_intent_alert_captured_at() is not None

    def test_an_unknown_intent_still_reports_its_alert(self) -> None:
        strategy, key = self._strategy_with_close_intent(landed=False)
        strategy.mark_position_intent_unknown(
            key, source="executor_position_tracker", detail="no reply")

        assert "was not confirmed" in strategy.take_unconfirmed_intent_alert()

    def test_a_refused_intent_still_reports_its_alert(self) -> None:
        strategy = exit_strategy(executor_api_enabled=True)
        key = strategy.intent_identity(INTENT_ACTION_UPDATE, "BTC/USDC", position_id="pos-1")
        strategy.register_position_intent(
            INTENT_ACTION_UPDATE, "BTC/USDC", order_id="update-1", position_id="pos-1")
        strategy.refuse_position_intent(key, source="executor_verdict_journal")
        strategy._raise_unconfirmed_intent_alert("UPDATE rejected by the executor", key)

        assert "rejected by the executor" in strategy.take_unconfirmed_intent_alert()

    def test_an_alert_for_a_vanished_intent_is_still_reported(self) -> None:
        strategy = exit_strategy(executor_api_enabled=True)
        strategy._raise_unconfirmed_intent_alert("CLOSE BTC/USDC was not confirmed", "close:gone")

        assert "was not confirmed" in strategy.take_unconfirmed_intent_alert()


async def test_a_fresh_trade_print_serves_the_loop_price_without_a_rest_call() -> None:
    fetch = AsyncMock(return_value={"last": 1.0})
    market_print = MarketPrint(price=101.5, timestamp_ms=int(NOW.timestamp() * 1000))
    context = monitor_context(
        fetch_current_ticker=fetch,
        latest_market_print=lambda: market_print,
    )

    assert await context.position_monitor._current_market_price(NOW) == 101.5
    fetch.assert_not_awaited()


async def test_a_stale_trade_print_falls_back_to_the_rest_ticker() -> None:
    fetch = AsyncMock(return_value={"last": 99.0})
    stale = MarketPrint(price=101.5, timestamp_ms=int((NOW.timestamp() - 120) * 1000))
    context = monitor_context(
        fetch_current_ticker=fetch,
        latest_market_print=lambda: stale,
    )

    assert await context.position_monitor._current_market_price(NOW) == 99.0
    fetch.assert_awaited_once()


async def test_without_a_trade_reader_the_loop_keeps_the_rest_ticker() -> None:
    fetch = AsyncMock(return_value={"last": 97.0})
    context = monitor_context(fetch_current_ticker=fetch, latest_market_print=lambda: None)

    assert await context.position_monitor._current_market_price(NOW) == 97.0
    fetch.assert_awaited_once()


async def test_every_closed_position_announces_the_dashboard_hook() -> None:
    hook = AsyncMock()
    context = monitor_context(on_position_closed=hook)

    await context.position_monitor.handle_position_closed("stop_loss")

    hook.assert_awaited_once_with()
