from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import MagicMock

import pytest

from src.managers.risk_manager import RiskManager
from src.trading.data_models import MarketConditions, Position
from src.trading.position_extractor import PositionExtractor
from src.trading.position_time_decay_policy import PositionTimeDecayPolicy
from src.trading.stop_loss_tightening_policy import StopLossTighteningPolicy
from src.trading.trading_strategy import TradingStrategy
from tests.conftest import (
    make_config,
    make_market_conditions,
    make_position,
    mock_brain,
    mock_persistence,
    mock_statistics,
)


def _strategy(
    policy: StopLossTighteningPolicy | None = None, **config_overrides: Any
) -> TradingStrategy:
    config_overrides.setdefault("SL_PROFIT_LOCK_ENABLED", True)
    strategy = TradingStrategy(
        logger=MagicMock(),
        persistence=mock_persistence(),
        brain_service=mock_brain(),
        statistics_service=mock_statistics(),
        memory_service=MagicMock(),
        risk_manager=MagicMock(),
        config=make_config(**config_overrides),
        tightening_policy=policy,
    )
    return strategy


class TestProfitLock:
    def test_tiers_protect_peak_profit_in_initial_risk_multiples(self) -> None:
        policy = StopLossTighteningPolicy(breakeven_progress=0.0)
        base = make_position(
            direction="SHORT", entry_price=100.0, stop_loss=102.5, take_profit=90.0,
            size=1.0, sl_distance_pct=0.025, max_profit_pct=5.0,
        )
        assert policy.profit_lock_floor(base, 95.0) == pytest.approx(97.0)
        at_half_r = make_position(
            direction="SHORT", entry_price=100.0, stop_loss=102.5, take_profit=90.0,
            size=1.0, sl_distance_pct=0.025, max_profit_pct=1.25,
        )
        assert policy.profit_lock_floor(at_half_r, 98.75) is None
        at_be = make_position(
            direction="SHORT", entry_price=100.0, stop_loss=102.5, take_profit=90.0,
            size=1.0, sl_distance_pct=0.025, max_profit_pct=1.875,
        )
        assert policy.profit_lock_floor(at_be, 98.125) == pytest.approx(100.0)

    def test_profit_lock_includes_costs_and_can_be_disabled(self) -> None:
        position = make_position(
            direction="SHORT", entry_price=100.0, stop_loss=102.5, take_profit=90.0,
            size=1.0, sl_distance_pct=0.025, max_profit_pct=5.0,
        )
        policy = StopLossTighteningPolicy(
            breakeven_progress=0.0, fee_percent=0.00075, slippage_percent=0.0005
        )
        floor = policy.profit_lock_floor(position, 95.0)
        assert floor == pytest.approx(policy.breakeven_price(position) - 3.0)
        assert StopLossTighteningPolicy(profit_lock_enabled=False).profit_lock_floor(position, 95.0) is None

    def test_live_metrics_tighten_the_stop_and_never_widen_it(self) -> None:
        strategy = _strategy(StopLossTighteningPolicy(breakeven_progress=0.0))
        strategy.current_position = make_position(
            direction="SHORT", entry_price=100.0, stop_loss=102.5, take_profit=90.0,
            size=1.0, sl_distance_pct=0.025, max_profit_pct=0.0,
        )
        import asyncio
        asyncio.run(strategy.check_stop_loss(95.0))
        current = strategy.current_position
        assert current is not None
        assert current.stop_loss == pytest.approx(97.0)
        strategy.current_position = make_position(
            direction="SHORT", entry_price=100.0, stop_loss=97.0, take_profit=90.0,
            size=1.0, sl_distance_pct=0.025, max_profit_pct=5.0,
        )
        asyncio.run(strategy.check_stop_loss(95.0))
        assert strategy.current_position.stop_loss == pytest.approx(97.0)

    def test_live_mode_queues_the_tightened_stop_for_executor_forwarding(self) -> None:
        strategy = _strategy(
            StopLossTighteningPolicy(breakeven_progress=0.0),
            EXECUTOR_API_ENABLED=True,
            EXECUTOR_API_URL="http://127.0.0.1:9199/decision",
        )
        strategy.current_position = make_position(
            direction="SHORT", entry_price=100.0, stop_loss=102.5, take_profit=90.0,
            size=1.0, sl_distance_pct=0.025, max_profit_pct=0.0,
        )
        import asyncio
        asyncio.run(strategy.check_reference_exit(95.0))
        decision = strategy.take_pending_local_update_decision()
        assert decision is not None and decision.action == "UPDATE"
        assert decision.stop_loss == pytest.approx(97.0)

    def test_a_breached_profit_lock_closes_instead_of_giving_the_gain_back(self) -> None:
        strategy = _strategy(StopLossTighteningPolicy(breakeven_progress=0.0))
        strategy.current_position = make_position(
            direction="SHORT", entry_price=100.0, stop_loss=102.5, take_profit=90.0,
            size=1.0, sl_distance_pct=0.025, max_profit_pct=5.0,
        )
        import asyncio
        assert asyncio.run(strategy.check_stop_loss(101.0)) == "stop_loss"
        assert strategy.current_position is None


class TestPositionTimeDecay:
    @staticmethod
    def _position(entry_trend: str = "BULLISH", max_profit_at: datetime | None = None) -> Position:
        return make_position(
            direction="SHORT", entry_price=100.0, stop_loss=105.0, take_profit=90.0,
            entry_time=datetime(2026, 1, 1, tzinfo=UTC),
            trend_direction_at_entry=entry_trend,
            max_profit_pct=1.0,
            max_profit_at=max_profit_at,
        )

    def test_counter_trend_stages_review_stale_justify_and_force(self) -> None:
        policy = PositionTimeDecayPolicy()
        position = self._position()
        now = datetime(2026, 1, 1, 4, tzinfo=UTC)
        assert policy.evaluate(position, now=now, timeframe_minutes=60).stage == "review"
        stale_at = datetime(2026, 1, 1, 3, tzinfo=UTC)
        position = self._position(max_profit_at=stale_at)
        assert policy.evaluate(position, now=datetime(2026, 1, 1, 7, tzinfo=UTC), timeframe_minutes=60).stage == "stale"
        assert policy.evaluate(position, now=datetime(2026, 1, 1, 10, tzinfo=UTC), timeframe_minutes=60).stage == "justify"
        assert policy.evaluate(position, now=datetime(2026, 1, 1, 13, tzinfo=UTC), timeframe_minutes=60).force_close is True

    def test_confirmed_trend_flip_with_locked_profit_allows_continuation(self) -> None:
        policy = PositionTimeDecayPolicy()
        position = self._position()
        position = replace(position, stop_loss=99.0)
        conditions = make_market_conditions(trend_direction="BEARISH", adx=30.0)
        status = policy.evaluate(
            position, now=datetime(2026, 1, 1, 13, tzinfo=UTC), timeframe_minutes=60,
            market_conditions=conditions, breakeven_price=100.0,
        )
        assert status.stage == "trend_exception"
        assert status.force_close is False

    def test_trend_following_positions_are_not_force_closed(self) -> None:
        policy = PositionTimeDecayPolicy()
        position = self._position(entry_trend="BEARISH")
        status = policy.evaluate(position, now=datetime(2026, 1, 2, tzinfo=UTC), timeframe_minutes=60)
        assert status.force_close is False
        assert status.counter_trend is False

    @pytest.mark.asyncio
    async def test_time_decay_force_close_books_a_paper_exit_even_on_hold(self) -> None:
        strategy = _strategy()
        strategy.extractor = PositionExtractor()
        strategy.current_position = make_position(
            direction="SHORT", entry_price=100.0, stop_loss=105.0, take_profit=90.0,
            entry_time=datetime.now(UTC) - timedelta(hours=13),
            trend_direction_at_entry="BULLISH", max_profit_pct=1.0,
        )
        result = {
            "current_price": 100.0,
            "analysis": {
                "signal": "HOLD", "confidence": 80, "stop_loss": None,
                "take_profit": None, "reasoning": "hold",
            },
        }
        await strategy.process_analysis(result, "BTC/USDC", market_price=100.0)
        assert strategy.current_position is None
        saved = strategy.persistence.async_save_trade_decision.await_args_list
        assert any("Position closed: time_decay" in call.args[0].reasoning for call in saved)

    def test_position_context_keeps_the_trend_exception_open(self) -> None:
        strategy = _strategy()
        strategy.statistics_service.get_current_capital = MagicMock(return_value=10000.0)
        strategy.brain_service.get_dynamic_thresholds = MagicMock(return_value={})
        strategy.current_position = make_position(
            direction="SHORT", entry_price=100.0, stop_loss=99.0, take_profit=90.0,
            size=1.0, entry_time=datetime.now(UTC) - timedelta(hours=13),
            trend_direction_at_entry="BULLISH", max_profit_pct=1.0,
        )
        context = strategy.get_position_context(current_price=95.0)
        decay_lines = [line for line in context.splitlines() if line.startswith("- Time Decay:")]
        assert len(decay_lines) == 1
        assert "unless the live trend flipped in favor" in decay_lines[0]
        assert "the thesis did not become a confirmed trend" not in context
