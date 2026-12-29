from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.trading.data_models import MarketConditions, RiskAssessment
from src.trading.guards.transitional_di import TransitionalDiGuard
from src.trading.order_lifecycle import OrderIntent
from src.trading.strategy_profile import (
    normalize_strategy_profile,
    strategy_profile_policy,
)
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
CAPITAL = 10000.0
THRESHOLDS = {"adx_strong_threshold": 25.0}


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


def _strategy(
    tmp_path: Path,
    *,
    profile: str = "default",
    paper: bool = True,
    journal: Path | None = None,
):
    persistence = mock_persistence()
    statistics = mock_statistics()
    statistics.get_current_capital.return_value = CAPITAL
    brain = mock_brain()
    brain.get_dynamic_thresholds.return_value = {}
    risk_manager = MagicMock()
    risk_manager.get_and_clear_frictions.return_value = []
    config = make_config(
        STRATEGY_PROFILE=profile,
        PAPER_MODE=paper,
        TRANSACTION_FEE_PERCENT=FEE,
        SLIPPAGE_PERCENT=SLIP,
        SL_PROFIT_LOCK_ENABLED=False,
        BOT_INTENT_JOURNAL_PATH=str(journal or (tmp_path / "intents.jsonl")),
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


def _scenario(side: str, stop: float, take: float, p_win: float = 0.30) -> list[dict]:
    return [{
        "side": side,
        "entry_price": 100.0,
        "stop_loss": stop,
        "take_profit": take,
        "size_fraction": 0.05,
        "p_win": p_win,
    }]


@pytest.mark.parametrize(
    ("profile", "ev_gate", "nearest_tp", "di_enabled", "paper_only"),
    [
        ("default", True, True, True, False),
        ("current", True, True, True, True),
        ("current+", True, True, True, True),
        ("classic", False, False, False, True),
        ("minimal", False, False, False, True),
    ],
)
def test_strategy_profile_policy_matrix(
    profile: str, ev_gate: bool, nearest_tp: bool, di_enabled: bool, paper_only: bool,
) -> None:
    policy = strategy_profile_policy(profile)
    assert policy.name == profile
    assert policy.ev_gate_enabled is ev_gate
    assert policy.nearest_tp_enforcement is nearest_tp
    assert policy.transitional_di_enabled is di_enabled
    assert policy.paper_only is paper_only


def test_strategy_profile_defaults_and_rejects_unknown() -> None:
    assert normalize_strategy_profile(None) == "default"
    assert normalize_strategy_profile("") == "default"
    assert normalize_strategy_profile(" CLASSIC ") == "classic"
    with pytest.raises(ValueError):
        normalize_strategy_profile("swing")


@pytest.mark.parametrize("profile", ["classic", "minimal"])
@pytest.mark.parametrize(
    ("signal", "side", "stop", "take"),
    [("BUY", "LONG", 95.0, 110.0), ("SELL", "SHORT", 105.0, 90.0)],
)
async def test_diagnostic_ev_never_blocks_either_direction_in_paper(
    tmp_path: Path, profile: str, signal: str, side: str, stop: float, take: float,
) -> None:
    strategy, persistence, brain = _strategy(tmp_path, profile=profile)
    brain.get_dynamic_thresholds.return_value = THRESHOLDS
    strategy.risk_manager.calculate_entry_parameters.return_value = _risk(
        side, 100.0, stop, take
    )
    conditions = MarketConditions(
        atr=0.4, choppiness=48.08, adx=10.49, plus_di=25.93, minus_di=18.49,
    )

    decision = await strategy._open_new_position(
        signal=signal, confidence="HIGH", stop_loss=stop, take_profit=take,
        position_size=0.05, current_price=100.0, symbol="BTC/USDT",
        reasoning="setup", market_conditions=conditions,
        nearest_level_check={"mismatches": [
            {"side": side, "origin": "analysis", "claimed_tp": take,
             "nearest": 101.0, "sources": ["support"]},
            {"side": side, "origin": "ev_scenarios", "claimed_tp": take,
             "nearest": 101.0, "sources": ["support"]},
        ]},
        ev_scenarios=_scenario(side, stop, take),
    )

    assert decision.action == signal
    assert strategy.current_position is not None
    persistence.async_save_position.assert_awaited_once()
    brain.vector_memory.store_blocked_trade.assert_not_called()
    assert decision.indicators_json["p_be"] > 0
    assert decision.indicators_json["margin_pp"] < 0
    assert decision.indicators_json["net_rr"] > 0
    assert decision.indicators_json["transitional_di_inputs"] == {
        "choppiness": 48.08,
        "adx": 10.49,
        "plus_di": 25.93,
        "minus_di": 18.49,
        "adx_strong_threshold": 25.0,
    }
    assert decision.indicators_json["nearest_level_check"] == {"mismatches": [
        {"side": side, "origin": "analysis", "claimed_tp": take,
         "nearest": 101.0, "sources": ["support"]},
    ]}


@pytest.mark.parametrize("profile", ["classic", "minimal"])
async def test_diagnostic_ev_missing_scenarios_do_not_block_paper(
    tmp_path: Path, profile: str,
) -> None:
    strategy, persistence, brain = _strategy(tmp_path, profile=profile)
    strategy.risk_manager.calculate_entry_parameters.return_value = _risk(
        "LONG", 100.0, 95.0, 110.0
    )

    decision = await strategy._open_new_position(
        signal="BUY", confidence="HIGH", stop_loss=95.0, take_profit=110.0,
        position_size=0.05, current_price=100.0, symbol="BTC/USDT",
        reasoning="setup", market_conditions=MarketConditions(atr=0.4),
        nearest_level_check={"mismatches": []},
        ev_scenarios=[],
    )

    assert decision.action == "BUY"
    assert strategy.current_position is not None
    persistence.async_save_position.assert_awaited_once()
    brain.vector_memory.store_blocked_trade.assert_not_called()
    assert decision.indicators_json["nearest_level_check"] == {"mismatches": []}


@pytest.mark.parametrize("profile", ["default", "current", "current+"])
@pytest.mark.parametrize(
    ("signal", "side", "stop", "take"),
    [("BUY", "LONG", 95.0, 110.0), ("SELL", "SHORT", 105.0, 90.0)],
)
async def test_full_profiles_still_block_negative_ev_in_paper(
    tmp_path: Path, profile: str, signal: str, side: str, stop: float, take: float,
) -> None:
    strategy, persistence, brain = _strategy(tmp_path, profile=profile)
    strategy.risk_manager.calculate_entry_parameters.return_value = _risk(
        side, 100.0, stop, take
    )

    decision = await strategy._open_new_position(
        signal=signal, confidence="HIGH", stop_loss=stop, take_profit=take,
        position_size=0.05, current_price=100.0, symbol="BTC/USDT",
        reasoning="setup", market_conditions=MarketConditions(atr=0.4),
        ev_scenarios=_scenario(side, stop, take),
    )

    assert decision.action == "HOLD"
    assert strategy.current_position is None
    persistence.async_save_position.assert_not_awaited()
    assert brain.vector_memory.store_blocked_trade.call_args.kwargs["guard_type"] == "ev_gate"


@pytest.mark.parametrize("profile", ["classic", "current", "current+", "minimal"])
def test_named_profiles_refuse_live_mode(tmp_path: Path, profile: str) -> None:
    with pytest.raises(ValueError) as exc_info:
        _strategy(tmp_path, profile=profile, paper=False)
    assert str(exc_info.value) == (
        f"Strategy profile '{profile}' is paper-only; "
        "disable the executor or use profile 'default'"
    )


def test_default_profile_allows_live_mode(tmp_path: Path) -> None:
    strategy, _, _ = _strategy(tmp_path, profile="default", paper=False)
    assert strategy.strategy_profile == "default"


def _di_intent(signal: str = "SELL") -> OrderIntent:
    direction = "LONG" if signal == "BUY" else "SHORT"
    return OrderIntent(
        order_id="order-profile",
        signal=signal,
        direction=direction,
        symbol="BTC/USDT",
        confidence="MEDIUM",
        current_price=100.0,
        stop_loss=105.0 if signal == "SELL" else 95.0,
        take_profit=90.0 if signal == "SELL" else 110.0,
        position_size=0.02,
        market_conditions=MarketConditions(choppiness=48.08, adx=10.49, plus_di=25.93, minus_di=18.49),
    )


@pytest.mark.parametrize("profile", ["classic", "minimal"])
def test_di_guard_passes_for_diagnostic_profiles_in_paper(profile: str) -> None:
    config = make_config(STRATEGY_PROFILE=profile, PAPER_MODE=True)
    result = TransitionalDiGuard(lambda: THRESHOLDS).check(
        _di_intent(), capital=CAPITAL, config=config,
    )
    assert result.passed is True
    assert "disables the DI filter" in result.reason
    assert result.metadata["strategy_profile"] == profile


@pytest.mark.parametrize("profile", ["default", "current", "current+"])
def test_di_guard_still_blocks_for_full_profiles_in_paper(profile: str) -> None:
    config = make_config(STRATEGY_PROFILE=profile, PAPER_MODE=True)
    result = TransitionalDiGuard(lambda: THRESHOLDS).check(
        _di_intent(), capital=CAPITAL, config=config,
    )
    assert result.passed is False
    assert result.guard_name == "transitional_di"


async def test_same_pair_and_time_profiles_keep_intents_isolated(tmp_path: Path) -> None:
    classic_journal = tmp_path / "classic" / "intents.jsonl"
    minimal_journal = tmp_path / "minimal" / "intents.jsonl"
    classic, classic_persistence, _ = _strategy(
        tmp_path, profile="classic", journal=classic_journal,
    )
    minimal, minimal_persistence, _ = _strategy(
        tmp_path, profile="minimal", journal=minimal_journal,
    )
    classic.risk_manager.calculate_entry_parameters.return_value = _risk(
        "LONG", 100.0, 95.0, 110.0
    )

    await classic._open_new_position(
        signal="BUY", confidence="HIGH", stop_loss=95.0, take_profit=110.0,
        position_size=0.05, current_price=100.0, symbol="BTC/USDT",
        reasoning="setup", market_conditions=MarketConditions(atr=0.4),
        ev_scenarios=_scenario("LONG", 95.0, 110.0),
    )

    assert classic.current_position is not None
    assert minimal.current_position is None
    assert classic_journal.exists()
    assert not minimal_journal.exists()
    assert classic.position_intents().recent(1)
    assert minimal.position_intents().recent(1) == []
    classic_persistence.async_save_position.assert_awaited_once()
    minimal_persistence.async_save_position.assert_not_awaited()
    assert classic_journal.read_text(encoding="utf-8") != ""
