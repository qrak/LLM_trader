from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import MagicMock

import pytest

from src.managers.persistence_manager import PersistenceManager
from src.managers.risk_manager import RiskManager
from src.trading.brain import TradingBrainService
from src.trading.data_models import (
    TRADE_POLICY_VERSION,
    Position,
    RiskAssessment,
)
from src.trading.executor_reconciliation import (
    ExitEvidence,
    PaperExitEvidence,
    position_identity,
)
from src.trading.lifecycle import INTENT_CONFIRMED, INTENT_REFUSED
from src.trading.market_conditions_extractor import MarketConditionsExtractor
from src.trading.position_extractor import PositionExtractor
from src.trading.stop_loss_tightening_policy import StopLossTighteningPolicy
from src.trading.trading_strategy import TradingStrategy
from src.utils.prompt_budget import PromptBudgetPolicy
from src.utils.token_counter import TokenCounter
from tests.conftest import (
    make_config,
    make_market_conditions,
    make_position,
    mock_brain,
    mock_persistence,
    mock_statistics,
    verified_market_evidence,
)


def _risk(**overrides: Any) -> RiskAssessment:
    values: dict[str, Any] = {
        "direction": "LONG",
        "entry_price": 100.0,
        "stop_loss": 97.0,
        "take_profit": 105.0,
        "quantity": 5.0,
        "size_pct": 0.05,
        "quote_amount": 500.0,
        "entry_fee": None,
        "sl_distance_pct": 0.03,
        "tp_distance_pct": 0.05,
        "rr_ratio": 5.0 / 3.0,
        "volatility_level": "MEDIUM",
        "regime_profile": "neutral",
        "model_stop_loss": 97.0,
        "model_take_profit": 110.0,
        "sl_source": "model",
        "tp_source": "policy",
        "tp_cap": {
            "category": "range/mean-reversion",
            "atr_multiple": 2.0,
            "max_distance_fraction": 0.05,
            "limit_price": 105.0,
            "model_tp": 110.0,
            "pre_cap_tp": 110.0,
            "corrected_tp": 105.0,
        },
    }
    values.update(overrides)
    return RiskAssessment(**values)


def _strategy(tmp_path, *, config_overrides: dict[str, Any] | None = None,
              learned_rule_filter: Any = None, policy: Any = None,
              position: Position | None = None):
    logger = MagicMock()
    persistence = mock_persistence()
    persistence.load_position.return_value = position
    brain = mock_brain()
    brain.get_dynamic_thresholds.return_value = {}
    brain.vector_memory.get_active_rules.return_value = []
    statistics = mock_statistics()
    statistics.get_current_capital.return_value = 10000.0
    risk_manager = MagicMock()
    risk_manager.get_and_clear_frictions.return_value = []
    values: dict[str, Any] = {
        "BOT_INTENT_JOURNAL_PATH": str(tmp_path / "position_intents.jsonl"),
        "EXECUTOR_API_ENABLED": False,
        "EXECUTOR_API_URL": "",
        "PAPER_MODE": False,
        "SL_PROFIT_LOCK_ENABLED": False,
    }
    if config_overrides:
        values.update(config_overrides)
    strategy = TradingStrategy(
        logger=logger,
        persistence=persistence,
        brain_service=brain,
        statistics_service=statistics,
        memory_service=MagicMock(),
        risk_manager=risk_manager,
        config=make_config(**values),
        position_extractor=PositionExtractor(),
        conditions_extractor=MarketConditionsExtractor(logger),
        tightening_policy=policy or StopLossTighteningPolicy(
            profit_lock_enabled=False, breakeven_progress=0.0
        ),
        learned_rule_filter=learned_rule_filter,
    )
    return strategy, brain, risk_manager


class TestRiskProvenance:
    def test_model_levels_keep_the_model_source(self) -> None:
        manager = RiskManager(MagicMock(), make_config())
        risk = manager.calculate_entry_parameters(
            "BUY", 100.0, 10000.0, "MEDIUM", stop_loss=97.0, take_profit=105.0,
            position_size=0.05,
            market_conditions=make_market_conditions(
                trend_direction="BULLISH", adx=40.0, choppiness=30.0,
                atr=2.0, atr_percentage=2.0,
            ),
        )
        assert risk.sl_source == "model" and risk.tp_source == "model"
        assert risk.model_stop_loss == 97.0 and risk.model_take_profit == 105.0
        assert risk.tp_cap is None

    def test_dynamic_levels_are_policy_made_and_carry_no_model_level(self) -> None:
        manager = RiskManager(MagicMock(), make_config())
        risk = manager.calculate_entry_parameters(
            "BUY", 100.0, 10000.0, "MEDIUM", position_size=0.05,
            market_conditions=make_market_conditions(atr=2.0, atr_percentage=2.0),
        )
        assert risk.sl_source == "policy" and risk.tp_source == "policy"
        assert risk.model_stop_loss is None and risk.model_take_profit is None
        assert risk.tp_cap is None

    def test_tp_cap_records_the_policy_source_and_the_clipped_levels(self) -> None:
        manager = RiskManager(MagicMock(), make_config())
        risk = manager.calculate_entry_parameters(
            "SELL", 100.0, 10000.0, "MEDIUM", stop_loss=102.4, take_profit=90.0,
            position_size=0.05,
            market_conditions=make_market_conditions(
                trend_direction="BULLISH", adx=20.0, atr=2.0, atr_percentage=2.0,
            ),
        )
        assert risk.tp_source == "policy"
        assert risk.model_take_profit == 90.0
        assert risk.tp_cap is not None
        assert risk.tp_cap["category"] == "counter-trend MEDIUM/LOW"
        assert risk.tp_cap["atr_multiple"] == 1.5
        assert risk.tp_cap["model_tp"] == 90.0
        assert risk.tp_cap["corrected_tp"] == pytest.approx(97.0)
        assert risk.take_profit == pytest.approx(97.0)


class TestPositionAttribution:
    def test_new_position_keeps_risk_sources_tp_cap_and_shadow_rule(self, tmp_path) -> None:
        rule_filter = MagicMock()
        rule_filter.find_match.return_value = {
            "rule_id": "rule_anti_1",
            "text": "Avoid the setup",
            "metadata": {"rule_type": "anti_pattern"},
        }
        strategy, _, risk_manager = _strategy(
            tmp_path,
            config_overrides={"LEARNED_RULE_ENFORCEMENT": "shadow"},
            learned_rule_filter=rule_filter,
        )
        risk_manager.calculate_entry_parameters.return_value = _risk()
        decision = asyncio.run(strategy._open_new_position(
            signal="BUY", confidence="HIGH", stop_loss=97.0, take_profit=105.0,
            position_size=0.05, current_price=100.0, symbol="BTC/USDC",
            reasoning="Breakout continuation",
            market_conditions=make_market_conditions(adx=30.0),
        ))
        position = strategy.current_position
        assert decision.action == "BUY" and position is not None
        assert position.policy_version == TRADE_POLICY_VERSION
        assert position.entry_source == "model"
        assert (position.sl_source, position.tp_source) == ("model", "policy")
        assert (position.model_stop_loss, position.model_take_profit) == (97.0, 110.0)
        assert (position.initial_stop_loss, position.initial_take_profit) == (97.0, 105.0)
        assert position.tp_cap == _risk().tp_cap
        assert position.shadow_rule_id == "rule_anti_1"
        assert position.exit_source == "unknown"

    def test_active_rule_rejection_creates_no_position_with_shadow_id(self, tmp_path) -> None:
        rule_filter = MagicMock()
        rule_filter.find_match.return_value = {
            "rule_id": "rule_anti_1",
            "text": "Avoid the setup",
            "metadata": {"rule_type": "anti_pattern"},
        }
        strategy, brain, risk_manager = _strategy(
            tmp_path,
            config_overrides={"LEARNED_RULE_ENFORCEMENT": "active"},
            learned_rule_filter=rule_filter,
        )
        risk_manager.calculate_entry_parameters.return_value = _risk()
        decision = asyncio.run(strategy._open_new_position(
            signal="BUY", confidence="HIGH", stop_loss=97.0, take_profit=105.0,
            position_size=0.05, current_price=100.0, symbol="BTC/USDC",
            reasoning="Breakout continuation",
            market_conditions=make_market_conditions(adx=30.0),
        ))
        assert decision.action == "HOLD"
        assert strategy.current_position is None
        brain.vector_memory.store_guard_rejection.assert_called_once()

    def test_model_update_sets_model_source(self, tmp_path) -> None:
        position = make_position(
            entry_price=100.0, stop_loss=95.0, take_profit=110.0, sl_distance_pct=0.05,
            tp_distance_pct=0.10, policy_version=TRADE_POLICY_VERSION,
            initial_stop_loss=95.0, initial_take_profit=110.0,
            sl_source="model", tp_source="model",
        )
        strategy, _, _ = _strategy(tmp_path, position=position)
        strategy.current_position = position
        updated = asyncio.run(strategy._update_position_parameters(
            stop_loss=97.5, take_profit=None, current_price=107.0, decision_price=107.0,
        ))
        current = strategy.current_position
        assert updated and current is not None
        assert current.stop_loss == pytest.approx(97.5)
        assert current.sl_source == "model"
        assert current.tp_source == "model"
        assert current.profit_lock_events == []

    def test_profit_lock_records_tier_change_and_policy_source(self, tmp_path) -> None:
        position = make_position(
            direction="SHORT", entry_price=100.0, stop_loss=102.5, take_profit=90.0,
            size=1.0, sl_distance_pct=0.025, tp_distance_pct=0.10,
            max_profit_pct=0.0, policy_version=TRADE_POLICY_VERSION,
            initial_stop_loss=102.5, initial_take_profit=90.0,
            sl_source="model", tp_source="model",
        )
        strategy, _, _ = _strategy(
            tmp_path,
            config_overrides={"SL_PROFIT_LOCK_ENABLED": True},
            policy=StopLossTighteningPolicy(profit_lock_enabled=True, breakeven_progress=0.0),
        )
        strategy.current_position = position
        assert asyncio.run(strategy.check_stop_loss(95.0)) is None
        current = strategy.current_position
        assert current is not None
        assert current.sl_source == "policy"
        assert len(current.profit_lock_events) == 1
        event = current.profit_lock_events[0]
        assert event["tier"] == 2.0 and event["fraction"] == 0.6
        assert event["old_sl"] == 102.5
        assert event["new_sl"] == pytest.approx(current.stop_loss)
        assert event["sl_change"] == pytest.approx(current.stop_loss - 102.5)
        assert event["r_multiple"] == pytest.approx(2.0)
        assert event["peak_profit_pct"] == pytest.approx(5.0)
        first_stop = current.stop_loss
        assert asyncio.run(strategy.check_stop_loss(94.0)) is None
        current = strategy.current_position
        assert current is not None
        assert current.stop_loss < first_stop
        assert len(current.profit_lock_events) == 1


class TestPositionPersistenceAttribution:
    def test_position_round_trip_keeps_attribution_fields(self, tmp_path) -> None:
        position = make_position(
            policy_version=TRADE_POLICY_VERSION,
            entry_source="model",
            sl_source="model",
            tp_source="policy",
            model_stop_loss=49000.0,
            model_take_profit=53000.0,
            initial_stop_loss=49000.0,
            initial_take_profit=52000.0,
            tp_cap={"category": "range/mean-reversion", "atr_multiple": 2.0,
                    "max_distance_fraction": 0.04, "limit_price": 52000.0,
                    "model_tp": 53000.0, "pre_cap_tp": 53000.0, "corrected_tp": 52000.0},
            profit_lock_events=[{"timestamp": "2026-09-17T00:05:00+00:00", "tier": 1.0,
                                  "fraction": 0.25, "old_sl": 49000.0, "new_sl": 49500.0,
                                  "sl_change": 500.0, "r_multiple": 1.2, "peak_profit_pct": 2.0}],
            shadow_rule_id="rule_anti_9",
        )
        PersistenceManager(MagicMock(), data_dir=str(tmp_path)).save_position(position)
        loaded = PersistenceManager(MagicMock(), data_dir=str(tmp_path)).load_position()
        assert loaded is not None
        for field in (
            "policy_version", "entry_source", "sl_source", "tp_source", "tp_cap",
            "profit_lock_events", "shadow_rule_id", "model_stop_loss", "model_take_profit",
            "initial_stop_loss", "initial_take_profit", "exit_source",
        ):
            assert getattr(loaded, field) == getattr(position, field), field
        manager = PersistenceManager(MagicMock(), data_dir=str(tmp_path))
        manager.load_position()
        assert manager.validate_loaded_position() == []
        restored = Position.from_dict(position.to_dict())
        assert restored.tp_cap == position.tp_cap
        assert restored.profit_lock_events == position.profit_lock_events


class TestUpdateSourceSettlement:
    @staticmethod
    def _payload(**overrides: Any) -> dict[str, Any]:
        values: dict[str, Any] = {
            "old_stop_loss": 95.0,
            "old_take_profit": 110.0,
            "new_stop_loss": 97.0,
            "new_take_profit": 112.0,
            "old_sl_source": "model",
            "old_tp_source": "model",
            "new_sl_source": "policy",
            "new_tp_source": "model",
        }
        values.update(overrides)
        return values

    async def test_executed_update_applies_new_levels_with_new_sources(self, tmp_path) -> None:
        position = make_position(
            symbol="BTC/USDT", entry_price=100.0, stop_loss=95.0, take_profit=110.0,
            policy_version=TRADE_POLICY_VERSION, initial_stop_loss=95.0,
            initial_take_profit=110.0, sl_source="model", tp_source="model",
        )
        strategy, _, _ = _strategy(tmp_path, position=position)
        strategy.current_position = position
        pending = strategy.register_position_intent(
            "UPDATE", position.symbol, order_id="update-exec",
            position_id=position_identity(position), payload=self._payload(),
        )
        verdict = await strategy._settle_update_intent(
            pending,
            {"order_id": "update-exec", "symbol": position.symbol, "verdict": "executed"},
        )
        current = strategy.current_position
        assert verdict == INTENT_CONFIRMED and current is not None
        assert (current.stop_loss, current.take_profit) == (97.0, 112.0)
        assert (current.sl_source, current.tp_source) == ("policy", "model")

    async def test_refused_update_restores_old_levels_sources_and_drops_lock_event(self, tmp_path) -> None:
        event = {
            "timestamp": "2026-09-17T00:05:00+00:00", "tier": 2.0, "fraction": 0.6,
            "old_sl": 102.5, "new_sl": 97.0, "sl_change": -5.5,
            "r_multiple": 2.0, "peak_profit_pct": 5.0,
        }
        position = make_position(
            symbol="BTC/USDT", entry_price=100.0, stop_loss=97.0, take_profit=112.0,
            policy_version=TRADE_POLICY_VERSION, initial_stop_loss=95.0,
            initial_take_profit=110.0, sl_source="policy", tp_source="model",
            profit_lock_events=[event],
        )
        strategy, _, _ = _strategy(tmp_path, position=position)
        strategy.current_position = position
        pending = strategy.register_position_intent(
            "UPDATE", position.symbol, order_id="update-ref",
            position_id=position_identity(position),
            payload=self._payload(
                profit_lock_event_timestamps=["2026-09-17T00:05:00+00:00"],
            ),
        )
        verdict = await strategy._settle_update_intent(
            pending,
            {"order_id": "update-ref", "symbol": position.symbol, "verdict": "blocked"},
        )
        current = strategy.current_position
        assert verdict == INTENT_REFUSED and current is not None
        assert (current.stop_loss, current.take_profit) == (95.0, 110.0)
        assert (current.sl_source, current.tp_source) == ("model", "model")
        assert current.profit_lock_events == []


def _learning_brain():
    memory = MagicMock()
    memory.trade_count = 0
    memory.experience_exists.return_value = False
    brain = TradingBrainService(
        MagicMock(), MagicMock(), memory, timeframe_minutes=240,
        prompt_budget=PromptBudgetPolicy(TokenCounter(), MagicMock()),
    )
    return brain, memory


def _paper_quality() -> dict[str, Any]:
    return {"source": "paper_simulation", "paper": True, "eligible": True}


class TestExperienceAttribution:
    def test_closed_experience_carries_net_pnl_r_multiples_and_metadata(self) -> None:
        brain, memory = _learning_brain()
        position = make_position(
            symbol="BTC/USDT", entry_price=100.0, stop_loss=95.0, take_profit=110.0,
            size=1.0, entry_fee=0.1, sl_distance_pct=0.05, tp_distance_pct=0.10,
            paper=True, entry_execution_quality=_paper_quality(),
            policy_version=TRADE_POLICY_VERSION, entry_source="model",
            sl_source="model", tp_source="policy",
            initial_stop_loss=95.0, initial_take_profit=110.0,
            max_profit_pct=4.0, max_drawdown_pct=-2.0,
            tp_cap={"category": "range/mean-reversion", "atr_multiple": 2.0,
                    "max_distance_fraction": 0.10, "limit_price": 110.0,
                    "model_tp": 112.0, "pre_cap_tp": 112.0, "corrected_tp": 110.0},
            profit_lock_events=[{"timestamp": "2026-09-17T00:05:00+00:00", "tier": 1.0,
                                  "fraction": 0.25, "old_sl": 95.0, "new_sl": 97.5,
                                  "sl_change": 2.5, "r_multiple": 1.2, "peak_profit_pct": 2.0}],
            shadow_rule_id="rule_anti_1",
        )
        evidence = PaperExitEvidence(
            price=105.0, quantity=1.0, event_id="paper-1", fee=0.2, fee_currency="USDT",
        )
        stored = brain.update_from_closed_trade(
            position=position, close_price=105.0, close_reason="analysis_signal",
            market_conditions=make_market_conditions(), evidence=evidence,
        )
        assert stored is True
        call = memory.store_experience.call_args.kwargs
        metadata = call["metadata"]
        assert call["pnl_pct"] == pytest.approx(4.7)
        assert metadata["pnl_net_pct"] == pytest.approx(4.7)
        assert metadata["pnl_net_quote"] == pytest.approx(4.7)
        assert metadata["pnl_gross_pct"] == pytest.approx(5.0)
        assert metadata["pnl_currency"] == "USDT"
        assert metadata["pnl_costs_complete"] is True
        assert metadata["pnl_entry_fee"] == pytest.approx(0.1)
        assert metadata["pnl_exit_fee"] == pytest.approx(0.2)
        assert metadata["policy_version"] == TRADE_POLICY_VERSION
        assert (metadata["entry_source"], metadata["sl_source"], metadata["tp_source"]) == (
            "model", "model", "policy",
        )
        assert metadata["exit_source"] == "model"
        assert metadata["exit_reason"] == "analysis_signal"
        assert metadata["shadow_rule_id"] == "rule_anti_1"
        assert (metadata["original_sl"], metadata["original_tp"]) == (95.0, 110.0)
        assert (metadata["effective_sl"], metadata["effective_tp"]) == (95.0, 110.0)
        assert metadata["sl_change"] == pytest.approx(0.0)
        assert metadata["tp_cap_category"] == "range/mean-reversion"
        assert metadata["tp_cap_model_tp"] == 112.0
        assert metadata["tp_cap_effective_tp"] == 110.0
        assert metadata["profit_lock_tier"] == 1.0
        assert metadata["profit_lock_fraction"] == 0.25
        assert metadata["profit_lock_sl_from"] == 95.0
        assert metadata["profit_lock_sl_to"] == 97.5
        assert metadata["profit_lock_sl_change"] == 2.5
        assert metadata["profit_lock_count"] == 1
        assert metadata["mfe_r"] == pytest.approx(0.8)
        assert metadata["mae_r"] == pytest.approx(-0.4)
        assert metadata["realized_r"] == pytest.approx(0.94)
        assert metadata["tp_progress_at_peak"] == pytest.approx(0.4)
        assert metadata["tp_reached_at_peak"] is False

    def test_live_exit_fee_in_another_currency_is_unknown_not_subtracted(self) -> None:
        brain, memory = _learning_brain()
        position = make_position(
            symbol="BTC/USDT", entry_price=100.0, stop_loss=95.0, take_profit=110.0,
            size=1.0, entry_fee=0.05, sl_distance_pct=0.05, tp_distance_pct=0.10,
            paper=False, entry_execution_quality=verified_market_evidence(),
            policy_version=TRADE_POLICY_VERSION,
        )
        evidence = ExitEvidence(
            source="executor_exit_journal", price=105.0, quantity=1.0,
            event_id="ev-1", fee=0.2, fee_currency="BTC",
            fill_verification="verified", market_verification=verified_market_evidence(105.0),
        )
        stored = brain.update_from_closed_trade(
            position=position, close_price=105.0, close_reason="take_profit",
            market_conditions=make_market_conditions(), evidence=evidence,
        )
        assert stored is True
        metadata = memory.store_experience.call_args.kwargs["metadata"]
        assert metadata["pnl_net_pct"] == pytest.approx(4.95)
        assert metadata["pnl_costs_complete"] is False
        assert metadata["pnl_entry_fee"] == pytest.approx(0.05)
        assert "pnl_exit_fee" not in metadata

    def test_unmeasured_excursions_stay_absent(self) -> None:
        brain, memory = _learning_brain()
        position = make_position(
            entry_price=100.0, stop_loss=95.0, take_profit=110.0, size=1.0,
            paper=True, entry_execution_quality=_paper_quality(), entry_fee=0.0,
            sl_distance_pct=0.05, max_profit_pct=0.0, max_drawdown_pct=0.0,
            policy_version=TRADE_POLICY_VERSION,
        )
        evidence = PaperExitEvidence(
            price=105.0, quantity=1.0, event_id="paper-2", fee=0.0, fee_currency="USDT",
        )
        assert brain.update_from_closed_trade(
            position=position, close_price=105.0, close_reason="analysis_signal",
            market_conditions=make_market_conditions(), evidence=evidence,
        ) is True
        metadata = memory.store_experience.call_args.kwargs["metadata"]
        assert "mfe_r" not in metadata and "mae_r" not in metadata
        assert "tp_progress_at_peak" not in metadata and "tp_reached_at_peak" not in metadata
        assert metadata["realized_r"] == pytest.approx(1.0)
