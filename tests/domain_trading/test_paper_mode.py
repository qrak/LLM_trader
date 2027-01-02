from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.notifiers.base_notifier import BaseNotifier
from src.trading.brain import TradingBrainService
from src.trading.data_models import (
    MarketConditions,
    RiskAssessment,
    TradeDecision,
)
from src.trading.executor_reconciliation import (
    ExitRecords,
    PaperExitEvidence,
    position_identity,
)
from src.trading.statistics_calculator import StatisticsCalculator
from src.trading.trading_strategy import TradingStrategy
from tests.conftest import (
    make_config,
    make_position,
    mock_brain,
    mock_persistence,
    mock_statistics,
    null_logger,
    verified_market_evidence,
)

ENTRY_TIME = datetime(2026, 12, 5, 20, 2, 43, tzinfo=UTC)


def _paper_config(tmp_path: Path, **overrides):
    return make_config(
        **{
            "EXECUTOR_API_ENABLED": False,
            "EXECUTOR_API_URL": "",
            "PAPER_MODE": True,
            "BOT_INTENT_JOURNAL_PATH": str(tmp_path / "bot_position_intents.jsonl"),
            **overrides,
        }
    )


def _strategy(tmp_path: Path, position=None, **config_overrides):
    logger = null_logger()
    persistence = mock_persistence()
    persistence.load_position.return_value = position
    statistics = mock_statistics()
    statistics.get_current_capital.return_value = 10000.0
    brain = mock_brain()
    brain.get_dynamic_thresholds.return_value = {}
    strategy = TradingStrategy(
        logger=logger,
        persistence=persistence,
        brain_service=brain,
        statistics_service=statistics,
        memory_service=MagicMock(),
        risk_manager=MagicMock(),
        config=_paper_config(tmp_path, **config_overrides),
        position_extractor=MagicMock(),
    )
    return strategy, persistence, statistics


def _paper_position(**overrides):
    values = {
        "symbol": "BTC/USDT",
        "direction": "LONG",
        "entry_price": 100.0,
        "stop_loss": 95.0,
        "take_profit": 110.0,
        "size": 1.0,
        "entry_time": ENTRY_TIME,
        "paper": True,
    }
    values.update(overrides)
    return make_position(**values)


def test_paper_evidence_is_learnable_where_a_missing_fill_is_not() -> None:

    evidence = PaperExitEvidence(price=100.0, quantity=1.0, event_id="paper-1")

    assert ExitRecords.is_learnable(evidence) == (True, "")
    assert ExitRecords.is_learnable(None)[0] is False


def test_paper_fill_prices_move_adversely_on_both_sides(tmp_path: Path) -> None:
    strategy, _, _ = _strategy(tmp_path)
    rate = strategy.config.SLIPPAGE_PERCENT

    assert strategy._paper_fill_price(100.0, "LONG", exiting=False) == pytest.approx(100 * (1 + rate))
    assert strategy._paper_fill_price(100.0, "SHORT", exiting=False) == pytest.approx(100 * (1 - rate))
    assert strategy._paper_fill_price(100.0, "LONG", exiting=True) == pytest.approx(100 * (1 - rate))
    assert strategy._paper_fill_price(100.0, "SHORT", exiting=True) == pytest.approx(100 * (1 + rate))


def test_zero_slippage_keeps_the_market_price(tmp_path: Path) -> None:
    strategy, _, _ = _strategy(tmp_path, SLIPPAGE_PERCENT=0.0)

    assert strategy._paper_fill_price(100.0, "LONG", exiting=False) == 100.0
    assert strategy._paper_fill_price(100.0, "SHORT", exiting=True) == 100.0


def _entry_risk(direction: str, *, stop_loss: float, take_profit: float, rr_ratio: float) -> RiskAssessment:
    return RiskAssessment(
        direction=direction,
        entry_price=100.0,
        stop_loss=stop_loss,
        take_profit=take_profit,
        quantity=5.0,
        size_pct=0.05,
        quote_amount=500.0,
        entry_fee=None,
        sl_distance_pct=0.01,
        tp_distance_pct=0.10,
        rr_ratio=rr_ratio,
        volatility_level="MEDIUM",
        regime_profile="neutral",
    )


@pytest.mark.parametrize(
    ("signal", "direction", "stop_loss", "take_profit"),
    [
        pytest.param("BUY", "LONG", 99.0, 101.0, id="long"),
        pytest.param("SELL", "SHORT", 101.0, 99.0, id="short"),
    ],
)
async def test_paper_entry_rr_gate_and_feedback_use_the_slippage_adjusted_fill(
    tmp_path: Path,
    signal: str,
    direction: str,
    stop_loss: float,
    take_profit: float,
) -> None:
    strategy, persistence, _ = _strategy(tmp_path)
    memory = MagicMock()
    strategy.brain_service.vector_memory = memory
    strategy.risk_manager.calculate_entry_parameters.return_value = _entry_risk(
        direction, stop_loss=stop_loss, take_profit=take_profit, rr_ratio=1.0
    )
    strategy.risk_manager.get_and_clear_frictions.return_value = [{"guard_type": "risk_friction"}]

    decision = await strategy._open_new_position(
        signal=signal,
        confidence="HIGH",
        stop_loss=stop_loss,
        take_profit=take_profit,
        position_size=0.05,
        current_price=100.0,
        symbol="BTC/USDT",
        reasoning="setup",
        market_conditions=MarketConditions(atr=0.5),
    )

    rate = strategy.config.SLIPPAGE_PERCENT
    fill = 100.0 * (1 + rate) if direction == "LONG" else 100.0 * (1 - rate)
    risk_distance = abs(stop_loss - fill)
    reward = abs(take_profit - fill)
    expected_rr = reward / risk_distance
    assert expected_rr < 1.0
    assert decision is not None and decision.action == "HOLD"
    assert strategy.current_position is None
    persistence.async_save_position.assert_not_awaited()
    calls = memory.store_blocked_trade.call_args_list
    assert [call.kwargs["guard_type"] for call in calls] == ["risk_friction", "rr_minimum"]
    assert all(call.kwargs["suggested_rr"] == pytest.approx(expected_rr) for call in calls)
    assert all(call.kwargs["required_rr"] == pytest.approx(1.0) for call in calls)
    assert calls[0].kwargs["suggested_sl_pct"] == pytest.approx(risk_distance / fill)


@pytest.mark.parametrize(
    ("signal", "direction", "stop_loss", "take_profit"),
    [
        pytest.param("BUY", "LONG", 99.0, 110.0, id="long"),
        pytest.param("SELL", "SHORT", 101.0, 90.0, id="short"),
    ],
)
async def test_paper_entry_uses_one_adjusted_risk_for_feedback_and_position(
    tmp_path: Path,
    signal: str,
    direction: str,
    stop_loss: float,
    take_profit: float,
) -> None:
    strategy, persistence, _ = _strategy(tmp_path)
    memory = MagicMock()
    strategy.brain_service.vector_memory = memory
    strategy.risk_manager.calculate_entry_parameters.return_value = _entry_risk(
        direction, stop_loss=stop_loss, take_profit=take_profit, rr_ratio=10.0
    )
    strategy.risk_manager.get_and_clear_frictions.return_value = [{"guard_type": "risk_friction"}]

    decision = await strategy._open_new_position(
        signal=signal,
        confidence="HIGH",
        stop_loss=stop_loss,
        take_profit=take_profit,
        position_size=0.05,
        current_price=100.0,
        symbol="BTC/USDT",
        reasoning="setup",
        market_conditions=MarketConditions(atr=0.5),
    )

    rate = strategy.config.SLIPPAGE_PERCENT
    fill = 100.0 * (1 + rate) if direction == "LONG" else 100.0 * (1 - rate)
    expected_rr = abs(take_profit - fill) / abs(stop_loss - fill)
    assert decision is not None and decision.action == signal
    position = strategy.current_position
    assert position is not None
    assert position.entry_price == pytest.approx(fill)
    assert position.size == pytest.approx(500.0 / fill)
    assert position.rr_ratio_at_entry == pytest.approx(expected_rr)
    assert position.quote_amount == pytest.approx(500.0)
    stored = memory.store_blocked_trade.call_args_list
    assert len(stored) == 1
    assert stored[0].kwargs["suggested_rr"] == pytest.approx(expected_rr)
    assert strategy.risk_manager.calculate_entry_parameters.call_count == 1
    assert persistence.async_save_position.await_count == 1


async def test_a_failure_after_the_paper_entry_is_saved_does_not_open_a_second_position(
    tmp_path: Path,
) -> None:
    strategy, persistence, _ = _strategy(tmp_path)
    strategy.risk_manager.calculate_entry_parameters.return_value = _entry_risk(
        "LONG", stop_loss=90.0, take_profit=130.0, rr_ratio=10.0
    )
    strategy.risk_manager.get_and_clear_frictions.return_value = []
    strategy.extractor = MagicMock()
    strategy.extractor.extract_trading_info.return_value = (
        "BUY", "HIGH", 90.0, 130.0, 0.05, "setup",
    )
    strategy.extractor.validate_signal.return_value = True
    strategy._conditions = MagicMock()
    strategy._conditions.extract_price.return_value = 100.0
    strategy._conditions.extract_market_conditions.return_value = MarketConditions(atr=0.4)
    strategy._conditions.extract_confluence_factors.return_value = ()
    strategy._record_trade_decision = AsyncMock(side_effect=OSError("disk unavailable"))
    analysis_result = {"analysis": {"signal": "BUY", "confidence": 80}}

    first = await strategy.process_analysis(analysis_result, "BTC/USDT")

    assert first is None
    assert strategy.current_position is not None
    assert persistence.async_save_position.await_count == 1

    strategy._record_trade_decision = AsyncMock(return_value=1)
    second = await strategy.process_analysis(analysis_result, "BTC/USDT")

    assert second is None
    assert strategy.current_position is not None
    assert persistence.async_save_position.await_count == 1


async def test_live_entry_keeps_the_market_price_without_paper_slippage(tmp_path: Path) -> None:
    strategy, _, _ = _strategy(tmp_path, PAPER_MODE=False, EXECUTOR_API_ENABLED=True)
    memory = MagicMock()
    strategy.brain_service.vector_memory = memory
    strategy.risk_manager.calculate_entry_parameters.return_value = _entry_risk(
        "LONG", stop_loss=99.0, take_profit=101.0, rr_ratio=1.0
    )
    strategy.risk_manager.get_and_clear_frictions.return_value = []

    decision = await strategy._open_new_position(
        signal="BUY",
        confidence="HIGH",
        stop_loss=99.0,
        take_profit=101.0,
        position_size=0.05,
        current_price=100.0,
        symbol="BTC/USDT",
        reasoning="setup",
        market_conditions=MarketConditions(atr=0.5),
    )

    assert decision is not None and decision.action == "BUY"
    position = strategy.current_position
    assert position is not None
    assert position.entry_price == pytest.approx(100.0)
    assert position.size == pytest.approx(5.0)
    assert position.rr_ratio_at_entry == pytest.approx(1.0)
    memory.store_blocked_trade.assert_not_called()


def test_an_open_executor_position_is_adopted_into_paper_mode(tmp_path: Path) -> None:

    position = make_position(entry_execution_quality=verified_market_evidence())
    strategy, persistence, _ = _strategy(tmp_path, position)

    assert strategy.current_position is position
    assert position.paper is True
    persistence.save_position.assert_called_once_with(position, strict=True)


async def test_a_paper_close_is_booked_net_of_the_simulated_fee(tmp_path: Path) -> None:

    position = _paper_position()
    strategy, persistence, statistics = _strategy(tmp_path, position)
    persistence.get_entry_decision_for_position = MagicMock(return_value=TradeDecision(
        timestamp=ENTRY_TIME, symbol="BTC/USDT", action="BUY", confidence="HIGH", price=100.0,
    ))

    reason = await strategy.check_stop_loss(94.0)

    assert reason == "stop_loss"
    assert strategy.current_position is None
    booked = persistence.async_save_trade_decision.await_args.args[0]
    fee_rate = strategy.config.TRANSACTION_FEE_PERCENT
    fill_price = 94.0 * (1 - strategy.config.SLIPPAGE_PERCENT)
    assert booked.price == pytest.approx(fill_price)
    assert booked.fee == pytest.approx(1.0 * fill_price * fee_rate)
    assert booked.execution_quality["paper"] is True
    statistics.recalculate.assert_called_once()
    assert persistence.async_save_position.await_args_list[-1].args == (None,)


async def test_two_concurrent_paper_exits_book_once(tmp_path: Path) -> None:

    position = _paper_position()
    strategy, persistence, statistics = _strategy(tmp_path, position)
    persistence.get_entry_decision_for_position = MagicMock(return_value=None)

    await asyncio.gather(
        strategy._book_paper_exit("stop_loss", 94.0),
        strategy._book_paper_exit("stop_loss", 94.0),
    )

    assert persistence.async_save_trade_decision.await_count == 1
    assert statistics.recalculate.call_count == 1


def _paper_row(action: str, price: float, fee: float, *, paper: bool) -> dict:

    quality: dict = {"eligible": True}
    if paper:
        quality["paper"] = True
    return {
        "id": 1,
        "action": action,
        "price": price,
        "quantity": 1.0,
        "quote_amount": 100.0,
        "fee": fee,
        "execution_quality": quality,
        "reasoning": "",
    }


def test_statistics_net_the_fee_only_for_paper_rows() -> None:

    entry = _paper_row("BUY", 100.0, 0.075, paper=False)
    paper_close = _paper_row("CLOSE_LONG", 110.0, 0.0825, paper=True)
    live_close = _paper_row("CLOSE_LONG", 110.0, 0.0825, paper=False)

    paper = StatisticsCalculator.scan_closed_trades([entry, paper_close]).trades[0]
    live = StatisticsCalculator.scan_closed_trades([entry, live_close]).trades[0]

    assert paper.pnl_quote == pytest.approx(10.0 - 0.1575)
    assert paper.pnl_pct == pytest.approx(9.8425)
    assert live.pnl_quote == pytest.approx(10.0)
    assert live.pnl_pct == pytest.approx(10.0)


async def test_a_paper_trade_with_a_gross_gain_is_a_net_loss_everywhere(tmp_path: Path) -> None:

    position = _paper_position(
        entry_fee=0.075, entry_execution_quality={"paper": True, "source": "paper_simulation", "eligible": True},
    )
    strategy, persistence, _ = _strategy(tmp_path, position)
    entry = TradeDecision(ENTRY_TIME, position.symbol, "BUY", "HIGH", 100.0, quantity=1, fee=0.075)
    persistence.get_entry_decision_for_position.return_value = entry
    strategy.post_mortem_service = MagicMock(analyze_closed_trade=AsyncMock(return_value=None))
    await strategy._book_paper_exit("analysis_signal", 100.1)
    close = persistence.async_save_trade_decision.await_args.args[0]
    assert "P&L: -0.10%" in close.reasoning
    rows = [entry.to_dict(), close.to_dict()]
    pnl = StatisticsCalculator.scan_closed_trades(rows).trades[0].pnl_pct
    assert strategy.post_mortem_service.analyze_closed_trade.await_args.kwargs["pnl"] == pytest.approx(pnl)
    notifier = MagicMock(config=strategy.config)
    summary = BaseNotifier.calculate_performance_stats(notifier, rows)
    assert summary is not None and summary["winning_trades"] == 0
    assert summary["last_closed_trade"]["pnl_pct"] == pytest.approx(pnl)
    assert summary["net_pnl"] == pytest.approx(pnl)
    brain = MagicMock(_trade_count=0, _reflection_interval=5)
    brain.experience_recorder.record_closed_trade.return_value = pnl
    evidence = PaperExitEvidence(close.price, 1, "paper-1", fee=close.fee)
    assert TradingBrainService.update_from_closed_trade(
        brain, position, close.price, "analysis_signal", position.conditions_at_entry, evidence=evidence,
    )
    assert brain.experience_recorder.record_closed_trade.call_args.kwargs["pnl_pct"] == pytest.approx(pnl)


async def test_prints_after_a_paper_exit_do_not_reach_the_lesson(tmp_path: Path) -> None:

    position = _paper_position()
    strategy, persistence, _ = _strategy(tmp_path, position)
    persistence.get_entry_decision_for_position = MagicMock(return_value=TradeDecision(
        timestamp=ENTRY_TIME, symbol="BTC/USDT", action="BUY", confidence="HIGH", price=100.0,
    ))

    async def print_during_post_mortem(**_kwargs):
        position.update_metrics(80.0)
        return MagicMock()

    strategy.post_mortem_service = MagicMock(
        analyze_closed_trade=AsyncMock(side_effect=print_during_post_mortem)
    )

    assert await strategy.check_stop_loss(94.0) == "stop_loss"

    learned = strategy.brain_service.update_from_closed_trade.call_args.kwargs["position"]
    assert learned.max_drawdown_pct == pytest.approx(-6.0)

def test_the_paper_prompt_context_has_no_executor_wording(tmp_path: Path) -> None:

    position = _paper_position(direction="SHORT", stop_loss=105.0, take_profit=90.0)
    strategy, _, _ = _strategy(tmp_path, position)
    strategy.position_intents().record(
        "ENTRY", position.symbol, key="entry-1", position_id=position_identity(position),
        state="confirmed", evidence="executor_verdict_journal", detail="executor receipt: settled",
    )

    context = strategy.get_position_context(current_price=99.0)

    assert "- SHORT BTC/USDT at " in context
    assert "executor" not in context.lower()
    assert "Execution proof" not in context
    assert "state:" not in context
