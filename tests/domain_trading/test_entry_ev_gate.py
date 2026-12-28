from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.trading.data_models import MarketConditions, RiskAssessment
from src.trading.entry_ev import EntryEVGate
from src.trading.trading_strategy import TradingStrategy
from tests.conftest import (
    make_config,
    mock_brain,
    mock_persistence,
    mock_statistics,
    null_logger,
)

FEE = 0.00075
SLIP = 0.0005


def _risk(direction: str, entry: float, stop: float, take: float, quote: float = 500.0) -> RiskAssessment:
    return RiskAssessment(
        direction=direction,
        entry_price=entry,
        stop_loss=stop,
        take_profit=take,
        quantity=quote / entry,
        size_pct=0.05,
        quote_amount=quote,
        entry_fee=None,
        sl_distance_pct=abs(entry - stop) / entry,
        tp_distance_pct=abs(take - entry) / entry,
        rr_ratio=abs(take - entry) / abs(entry - stop),
        volatility_level="MEDIUM",
        regime_profile="neutral",
    )


def _strategy(tmp_path: Path, *, paper: bool = True, fee: float = FEE, slippage: float = SLIP):
    persistence = mock_persistence()
    statistics = mock_statistics()
    statistics.get_current_capital.return_value = 10000.0
    brain = mock_brain()
    brain.get_dynamic_thresholds.return_value = {}
    risk_manager = MagicMock()
    risk_manager.get_and_clear_frictions.return_value = []
    config = make_config(
        PAPER_MODE=paper,
        TRANSACTION_FEE_PERCENT=fee,
        SLIPPAGE_PERCENT=slippage,
        SL_PROFIT_LOCK_ENABLED=False,
        BOT_INTENT_JOURNAL_PATH=str(tmp_path / "intents.jsonl"),
    )
    strategy = TradingStrategy(
        logger=null_logger(),
        persistence=persistence,
        brain_service=brain,
        statistics_service=statistics,
        memory_service=MagicMock(),
        risk_manager=risk_manager,
        config=config,
        position_extractor=MagicMock(),
    )
    return strategy, persistence, brain


def _short_scenario(p_win: float = 0.30) -> list[dict]:
    return [
        {"side": "SHORT", "entry_price": 467.90, "stop_loss": 472.90,
         "take_profit": 458.60, "size_fraction": 0.015, "p_win": p_win},
        {"side": "LONG", "entry_price": 467.90, "stop_loss": 464.60,
         "take_profit": 468.183, "size_fraction": 0.015, "p_win": 0.80},
    ]


async def test_bnb_short_with_pwin_030_after_slippage_is_held(tmp_path: Path) -> None:

    strategy, persistence, brain = _strategy(tmp_path)
    strategy.risk_manager.calculate_entry_parameters.return_value = _risk(
        "SHORT", 467.90, 472.90, 458.60, quote=150.22
    )

    decision = await strategy._open_new_position(
        signal="SELL", confidence="MEDIUM", stop_loss=472.90, take_profit=458.60,
        position_size=0.015, current_price=467.90, symbol="BNB/USDT",
        reasoning="boundary fade", market_conditions=MarketConditions(atr=0.4),
        ev_scenarios=_short_scenario(),
    )

    assert decision.action == "HOLD"
    assert strategy.current_position is None
    persistence.async_save_position.assert_not_awaited()
    blocked = brain.vector_memory.store_blocked_trade.call_args
    assert blocked.kwargs["guard_type"] == "ev_gate"
    assert blocked.kwargs["metadata"]["p_win"] == pytest.approx(0.30)
    assert blocked.kwargs["metadata"]["net_ev"] < 0


@pytest.mark.parametrize(
    ("signal", "direction", "stop", "take", "p_win", "expected"),
    [
        pytest.param("BUY", "LONG", 95.0, 110.0, 0.50, "BUY", id="long-positive"),
        pytest.param("SELL", "SHORT", 105.0, 90.0, 0.50, "SELL", id="short-positive"),
        pytest.param("BUY", "LONG", 95.0, 110.0, 0.10, "HOLD", id="long-negative"),
        pytest.param("SELL", "SHORT", 105.0, 90.0, 0.10, "HOLD", id="short-negative"),
    ],
)
async def test_ev_gate_handles_both_sides_and_signs(
    tmp_path: Path, signal: str, direction: str, stop: float, take: float,
    p_win: float, expected: str,
) -> None:

    strategy, persistence, _ = _strategy(tmp_path)
    strategy.risk_manager.calculate_entry_parameters.return_value = _risk(
        direction, 100.0, stop, take
    )
    scenarios = [{
        "side": direction, "entry_price": 100.0, "stop_loss": stop,
        "take_profit": take, "size_fraction": 0.05, "p_win": p_win,
    }]

    decision = await strategy._open_new_position(
        signal=signal, confidence="HIGH", stop_loss=stop, take_profit=take,
        position_size=0.05, current_price=100.0, symbol="BTC/USDT",
        reasoning="setup", market_conditions=MarketConditions(atr=0.4),
        ev_scenarios=scenarios,
    )

    assert decision.action == expected
    if expected == "HOLD":
        assert strategy.current_position is None
        persistence.async_save_position.assert_not_awaited()
    else:
        assert strategy.current_position is not None
        persistence.async_save_position.assert_awaited_once()


@pytest.mark.parametrize(
    ("side", "stop", "take"),
    [("LONG", 95.0, 110.0), ("SHORT", 105.0, 90.0)],
)
def test_ev_gate_charges_fees_on_both_sides(side: str, stop: float, take: float) -> None:

    no_fee = EntryEVGate.evaluate(
        side=side, p_win=0.5, entry_price=100.0, stop_loss=stop, take_profit=take,
        quote_amount=500.0, fee_rate=0.0, slippage_rate=0.0, entry_is_slipped=False,
    )
    fee_only = EntryEVGate.evaluate(
        side=side, p_win=0.5, entry_price=100.0, stop_loss=stop, take_profit=take,
        quote_amount=500.0, fee_rate=FEE, slippage_rate=0.0, entry_is_slipped=False,
    )
    total_fee = (
        fee_only.entry_fee
        + fee_only.p_win * fee_only.exit_fee_win
        + (1.0 - fee_only.p_win) * fee_only.exit_fee_loss
    )
    assert fee_only.entry_fee > 0
    assert fee_only.exit_fee_win > 0 and fee_only.exit_fee_loss > 0
    assert no_fee.net_ev - fee_only.net_ev == pytest.approx(total_fee)


@pytest.mark.parametrize(
    ("side", "pre_slipped_entry", "stop", "take"),
    [("LONG", 100.0 * (1 + SLIP), 95.0, 110.0), ("SHORT", 100.0 * (1 - SLIP), 105.0, 90.0)],
)
def test_ev_gate_slippage_is_not_counted_twice(
    side: str, pre_slipped_entry: float, stop: float, take: float,
) -> None:

    live = EntryEVGate.evaluate(
        side=side, p_win=0.5, entry_price=100.0, stop_loss=stop, take_profit=take,
        quote_amount=500.0, fee_rate=FEE, slippage_rate=SLIP, entry_is_slipped=False,
    )
    paper = EntryEVGate.evaluate(
        side=side, p_win=0.5, entry_price=pre_slipped_entry, stop_loss=stop,
        take_profit=take, quote_amount=500.0, fee_rate=FEE, slippage_rate=SLIP,
        entry_is_slipped=True,
    )
    assert paper.net_ev == pytest.approx(live.net_ev)
    assert paper.entry_price == pytest.approx(live.entry_price)


def test_bnb_short_flips_negative_only_when_slippage_is_included() -> None:

    without_slippage = EntryEVGate.evaluate(
        side="SHORT", p_win=0.30, entry_price=467.90, stop_loss=470.60,
        take_profit=458.60, quote_amount=150.22, fee_rate=FEE,
        slippage_rate=0.0, entry_is_slipped=False,
    )
    with_slippage = EntryEVGate.evaluate(
        side="SHORT", p_win=0.30, entry_price=467.90, stop_loss=470.60,
        take_profit=458.60, quote_amount=150.22, fee_rate=FEE,
        slippage_rate=SLIP, entry_is_slipped=False,
    )
    assert without_slippage.net_ev > 0
    assert with_slippage.net_ev < 0


@pytest.mark.parametrize(
    "scenarios",
    [
        pytest.param([], id="empty-list"),
        pytest.param(None, id="null"),
        pytest.param("bad", id="not-a-list"),
        pytest.param([{"side": "SHORT", "stop_loss": 470.60, "take_profit": 458.60}], id="missing-p-win"),
        pytest.param([{"side": "SHORT", "stop_loss": 470.60, "take_profit": 458.60, "p_win": 1.2}], id="invalid-p-win"),
        pytest.param([{"side": "LONG", "stop_loss": 464.60, "take_profit": 468.183, "p_win": 0.80}], id="alternative-side-only"),
        pytest.param([{"side": "SHORT", "stop_loss": 471.00, "take_profit": 458.60, "p_win": 0.80}], id="different-signal-levels"),
    ],
)
async def test_missing_or_invalid_structural_p_win_blocks(
    tmp_path: Path, scenarios,
) -> None:

    strategy, persistence, _ = _strategy(tmp_path)
    strategy.risk_manager.calculate_entry_parameters.return_value = _risk(
        "SHORT", 467.90, 472.90, 458.60, quote=150.22
    )

    decision = await strategy._open_new_position(
        signal="SELL", confidence="MEDIUM", stop_loss=472.90, take_profit=458.60,
        position_size=0.015, current_price=467.90, symbol="BNB/USDT",
        reasoning="boundary fade", market_conditions=MarketConditions(atr=0.4),
        ev_scenarios=scenarios,
    )

    assert decision.action == "HOLD"
    assert strategy.current_position is None
    persistence.async_save_position.assert_not_awaited()


async def test_absent_ev_scenarios_argument_keeps_non_model_entry_open(tmp_path: Path) -> None:

    strategy, persistence, _ = _strategy(tmp_path)
    strategy.risk_manager.calculate_entry_parameters.return_value = _risk(
        "LONG", 100.0, 95.0, 110.0
    )

    decision = await strategy._open_new_position(
        signal="BUY", confidence="HIGH", stop_loss=95.0, take_profit=110.0,
        position_size=0.05, current_price=100.0, symbol="BTC/USDT",
        reasoning="setup", market_conditions=MarketConditions(atr=0.4),
    )

    assert decision.action == "BUY"
    assert strategy.current_position is not None
    persistence.async_save_position.assert_awaited_once()


async def test_process_analysis_passes_model_ev_scenarios_to_the_gate(tmp_path: Path) -> None:

    strategy, persistence, _ = _strategy(tmp_path)
    strategy.extractor = MagicMock()
    strategy.extractor.extract_trading_info.return_value = ("BUY", "HIGH", 95.0, 110.0, 0.05, "setup")
    strategy.extractor.validate_signal.return_value = True
    strategy._conditions = MagicMock()
    strategy._conditions.extract_price.return_value = 100.0
    strategy._conditions.extract_market_conditions.return_value = MarketConditions(atr=0.4)
    strategy._conditions.extract_confluence_factors.return_value = ()
    strategy.risk_manager.calculate_entry_parameters.return_value = _risk(
        "LONG", 100.0, 95.0, 110.0
    )
    analysis_result = {
        "analysis": {"signal": "BUY", "confidence": 80},
        "ev_scenarios": [],
    }

    decision = await strategy.process_analysis(analysis_result, "BTC/USDT")

    assert decision is not None and decision.action == "HOLD"
    assert strategy.current_position is None
    persistence.async_save_position.assert_not_awaited()


def _paper_pwin_for_margin(
    direction: str, entry: float, stop: float, take: float,
    margin_pp: float, quote: float = 500.0,
) -> float:

    fill = entry * (1 + SLIP) if direction == "LONG" else entry * (1 - SLIP)
    base = EntryEVGate.evaluate(
        side=direction, p_win=0.5, entry_price=fill, stop_loss=stop,
        take_profit=take, quote_amount=quote, fee_rate=FEE,
        slippage_rate=SLIP, entry_is_slipped=True,
    )
    return base.p_be + margin_pp / 100.0


async def test_sol_short_pwin_040_paper_margin_blocks_with_diagnostics(
    tmp_path: Path,
) -> None:

    strategy, persistence, brain = _strategy(tmp_path)
    strategy.risk_manager.calculate_entry_parameters.return_value = _risk(
        "SHORT", 60.28, 60.91, 58.75, quote=150.22
    )
    scenarios = [{
        "side": "SHORT", "entry_price": 60.28, "stop_loss": 60.91,
        "take_profit": 58.75, "size_fraction": 0.015, "p_win": 0.40,
    }]

    decision = await strategy._open_new_position(
        signal="SELL", confidence="MEDIUM", stop_loss=60.91, take_profit=58.75,
        position_size=0.015, current_price=60.28, symbol="SOL/USDT",
        reasoning="boundary fade",
        market_conditions=MarketConditions(atr=0.396456, adx=22.22),
        ev_scenarios=scenarios,
    )

    assert decision.action == "HOLD"
    assert strategy.current_position is None
    persistence.async_save_position.assert_not_awaited()
    blocked = brain.vector_memory.store_blocked_trade.call_args
    assert blocked.kwargs["guard_type"] == "ev_gate"
    metadata = blocked.kwargs["metadata"]
    assert metadata["net_ev"] > 0
    assert metadata["p_win"] == pytest.approx(0.40)
    assert metadata["p_be"] == pytest.approx(0.3613)
    assert metadata["margin_pp"] == pytest.approx(3.87)
    assert metadata["gross_rr"] == pytest.approx(2.1293)
    assert metadata["net_rr"] == pytest.approx(1.7674)
    assert metadata["round_trip_cost_atr"] == pytest.approx(0.3799)
    visible = (
        metadata["reason"], blocked.kwargs["reasoning_snippet"],
        decision.reasoning,
    )
    assert all("5 pp" not in text and "threshold" not in text for text in visible)


async def test_sol_short_pwin_040_live_still_passes_positive_ev(tmp_path: Path) -> None:

    strategy, persistence, _ = _strategy(tmp_path, paper=False)
    strategy.risk_manager.calculate_entry_parameters.return_value = _risk(
        "SHORT", 60.28, 60.91, 58.75, quote=150.22
    )
    scenarios = [{
        "side": "SHORT", "entry_price": 60.28, "stop_loss": 60.91,
        "take_profit": 58.75, "size_fraction": 0.015, "p_win": 0.40,
    }]

    decision = await strategy._open_new_position(
        signal="SELL", confidence="MEDIUM", stop_loss=60.91, take_profit=58.75,
        position_size=0.015, current_price=60.28, symbol="SOL/USDT",
        reasoning="boundary fade",
        market_conditions=MarketConditions(atr=0.396456, adx=22.22),
        ev_scenarios=scenarios,
    )

    assert decision.action == "SELL"
    assert strategy.current_position is not None
    persistence.async_save_position.assert_awaited_once()
    assert decision.indicators_json["margin_pp"] == pytest.approx(3.87)
    assert decision.indicators_json["p_be"] == pytest.approx(0.3613)


async def test_sol_short_live_still_blocks_negative_ev(tmp_path: Path) -> None:

    strategy, persistence, brain = _strategy(tmp_path, paper=False)
    strategy.risk_manager.calculate_entry_parameters.return_value = _risk(
        "SHORT", 60.28, 60.91, 58.75, quote=150.22
    )
    scenarios = [{
        "side": "SHORT", "entry_price": 60.28, "stop_loss": 60.91,
        "take_profit": 58.75, "size_fraction": 0.015, "p_win": 0.35,
    }]

    decision = await strategy._open_new_position(
        signal="SELL", confidence="MEDIUM", stop_loss=60.91, take_profit=58.75,
        position_size=0.015, current_price=60.28, symbol="SOL/USDT",
        reasoning="boundary fade",
        market_conditions=MarketConditions(atr=0.396456, adx=22.22),
        ev_scenarios=scenarios,
    )

    assert decision.action == "HOLD"
    assert strategy.current_position is None
    persistence.async_save_position.assert_not_awaited()
    assert "net EV" in decision.reasoning
    metadata = brain.vector_memory.store_blocked_trade.call_args.kwargs["metadata"]
    assert metadata["margin_pp"] < 0


@pytest.mark.parametrize(
    ("signal", "direction", "entry", "stop", "take", "quote", "atr"),
    [
        pytest.param("SELL", "SHORT", 60.28, 60.91, 58.75, 150.22, 0.396456, id="sol-short"),
        pytest.param("BUY", "LONG", 100.0, 95.0, 110.0, 500.0, 1.0, id="long"),
    ],
)
@pytest.mark.parametrize(
    ("margin_pp", "opens"),
    [(0.0, False), (3.0, False), (5.0, True), (7.0, True)],
)
async def test_paper_margin_boundary_and_variants(
    tmp_path: Path, signal: str, direction: str, entry: float, stop: float,
    take: float, quote: float, atr: float, margin_pp: float, opens: bool,
) -> None:

    strategy, persistence, brain = _strategy(tmp_path)
    strategy.risk_manager.calculate_entry_parameters.return_value = _risk(
        direction, entry, stop, take, quote=quote
    )
    p_win = _paper_pwin_for_margin(direction, entry, stop, take, margin_pp, quote)
    scenarios = [{
        "side": direction, "entry_price": entry, "stop_loss": stop,
        "take_profit": take, "size_fraction": 0.05, "p_win": p_win,
    }]

    decision = await strategy._open_new_position(
        signal=signal, confidence="HIGH", stop_loss=stop, take_profit=take,
        position_size=0.05, current_price=entry, symbol="SOL/USDT",
        reasoning="margin variant", market_conditions=MarketConditions(atr=atr),
        ev_scenarios=scenarios,
    )

    if opens:
        assert decision.action == signal
        assert strategy.current_position is not None
        persistence.async_save_position.assert_awaited_once()
        assert decision.indicators_json["margin_pp"] == pytest.approx(margin_pp, abs=0.01)
        assert decision.indicators_json["p_be"] == pytest.approx(
            p_win - margin_pp / 100.0, abs=1e-4
        )
        assert decision.indicators_json["gross_rr"] > 0
        assert decision.indicators_json["net_rr"] > 0
        assert decision.indicators_json["round_trip_cost_atr"] > 0
    else:
        assert decision.action == "HOLD"
        assert strategy.current_position is None
        persistence.async_save_position.assert_not_awaited()
        metadata = brain.vector_memory.store_blocked_trade.call_args.kwargs["metadata"]
        assert metadata["margin_pp"] == pytest.approx(margin_pp, abs=0.01)
        assert metadata["p_be"] == pytest.approx(p_win - margin_pp / 100.0, abs=1e-4)
        if margin_pp == 3.0:
            assert metadata["net_ev"] > 0
        assert "5 pp" not in metadata["reason"]


async def test_cost_atr_is_diagnostic_without_blocking(tmp_path: Path) -> None:

    strategy, persistence, _ = _strategy(tmp_path)
    strategy.risk_manager.calculate_entry_parameters.return_value = _risk(
        "LONG", 100.0, 95.0, 110.0
    )
    p_win = _paper_pwin_for_margin("LONG", 100.0, 95.0, 110.0, 7.0)
    scenarios = [{
        "side": "LONG", "entry_price": 100.0, "stop_loss": 95.0,
        "take_profit": 110.0, "size_fraction": 0.05, "p_win": p_win,
    }]

    decision = await strategy._open_new_position(
        signal="BUY", confidence="HIGH", stop_loss=95.0, take_profit=110.0,
        position_size=0.05, current_price=100.0, symbol="SOL/USDT",
        reasoning="diagnostic", market_conditions=MarketConditions(atr=0.01),
        ev_scenarios=scenarios,
    )

    assert decision.action == "BUY"
    assert strategy.current_position is not None
    persistence.async_save_position.assert_awaited_once()
    assert decision.indicators_json["round_trip_cost_atr"] > 1.0
