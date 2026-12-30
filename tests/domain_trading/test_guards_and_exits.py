

from __future__ import annotations

import asyncio
import math
import tempfile
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.parsing.unified_parser import UnifiedParser
from src.platforms.binance_trade_stream import MarketPrint
from src.trading.data_models import Position
from src.trading.exit_monitor import ExitMonitor
from src.trading.guards import GuardResult
from src.trading.guards.configured_symbol import ConfiguredSymbolGuard
from src.trading.guards.max_position_size import MaxPositionSizeGuard
from src.trading.guards.pipeline import GuardPipeline
from src.trading.lifecycle import INTENT_ACTION_CLOSE
from src.trading.market_conditions_extractor import MarketConditionsExtractor
from src.trading.order_lifecycle import OrderIntent, OrderLifecycle
from src.trading.position_extractor import PositionExtractor
from src.trading.position_status_monitor import (
    PositionStatusMonitor,
)
from src.trading.stop_loss_tightening_policy import StopLossTighteningPolicy
from src.trading.trading_strategy import LocalExitRequest, TradingStrategy
from src.utils.format_utils import FormatUtils
from tests.conftest import (
    make_config,
    make_market_conditions,
    make_policy,
    make_position,
    mock_brain,
    mock_extractor,
    mock_persistence,
    mock_statistics,
    null_logger,
)

CAPITAL = 10000.0
CONFIG_PAIR = "BTC/USDC"
NOW = datetime(2026, 4, 30, 12, 0, tzinfo=UTC)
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
                "PAPER_MODE": False,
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
        market_conditions=make_market_conditions(atr=0.5),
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
        STRATEGY_PROFILE="default",
        SLIPPAGE_PERCENT=0.0005,
        TRANSACTION_FEE_PERCENT=0.00075,
        STOP_LOSS_CONFIRM_SECONDS=0.0,
        TAKE_PROFIT_CONFIRM_SECONDS=0.0,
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
    strategy._tightening_policy = make_policy(profit_lock_enabled=False)
    strategy._position_transition_lock = None
    strategy._booked_exit_events = set()
    strategy._position_intent_ledger = None
    strategy.config = SimpleNamespace(
        EXECUTOR_API_ENABLED=executor_api_enabled,
        EXECUTOR_API_URL="http://127.0.0.1:9199/decision" if executor_api_enabled else "",
        PAPER_MODE=False,
        STRATEGY_PROFILE="default",
        SLIPPAGE_PERCENT=0.0005,
        TRANSACTION_FEE_PERCENT=0.00075,
        STOP_LOSS_CONFIRM_SECONDS=0.0,
        TAKE_PROFIT_CONFIRM_SECONDS=0.0,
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
    defaults = make_policy()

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

    result = make_policy(swing_threshold=0.15).evaluate_update(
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

    policy = make_policy(swing_threshold=0.15)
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


class TestRealMarketExitCheck:
    def _monitor(self, **kwargs: Any) -> SimpleNamespace:
        kwargs.setdefault("reference_exits_enabled", lambda: True)
        kwargs.setdefault("strategy", exit_strategy(executor_api_enabled=True))
        return monitor_context(**kwargs)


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


    async def test_a_short_position_is_closed_when_the_real_price_rises(self) -> None:
        strategy = exit_strategy(direction="SHORT", executor_api_enabled=True)
        strategy.current_position = short_position(stop_loss=105.0, take_profit=85.0)
        forward = AsyncMock(return_value="pending")
        ctx = self._monitor(strategy=strategy, forward_local_close=forward)

        await ctx.position_monitor.check_reference_exits(105.5)

        assert forward.await_count == 1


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


async def test_every_closed_position_announces_the_dashboard_hook() -> None:
    hook = AsyncMock()
    context = monitor_context(on_position_closed=hook)

    await context.position_monitor.handle_position_closed("stop_loss")

    hook.assert_awaited_once_with()
