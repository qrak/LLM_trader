from unittest.mock import MagicMock

from src.managers.risk_manager import RiskManager
from src.trading.data_models import MarketConditions
from src.trading.learned_rules import LearnedRuleFilter
from src.trading.trading_strategy import TradingStrategy
from tests.conftest import (
    make_config,
    mock_brain,
    mock_extractor,
    mock_persistence,
    mock_statistics,
)


def rule(
    rule_id="rule-1", rule_type="anti_pattern", direction="LONG", regime="BULLISH",
    adx_bucket="HIGH_ADX", entry_confidence=None,
):
    metadata = {
        "rule_type": rule_type,
        "direction": direction,
        "regime": regime,
        "adx_bucket": adx_bucket,
    }
    if entry_confidence is not None:
        metadata["entry_confidence"] = entry_confidence
    return {
        "rule_id": rule_id,
        "text": "avoid longs in this regime",
        "metadata": metadata,
    }


def test_filter_matches_only_declared_direction_and_scope():
    conditions = MarketConditions(trend_direction="BULLISH", adx=27.0)
    filter_ = LearnedRuleFilter()
    assert filter_.find_match([rule()], conditions, "LONG")["rule_id"] == "rule-1"
    assert filter_.find_match([rule()], conditions, "SHORT") is None
    assert filter_.find_match([rule(regime="BEARISH")], conditions, "LONG") is None
    assert filter_.find_match([rule(adx_bucket="LOW_ADX")], conditions, "LONG") is None
    assert filter_.find_match([rule(rule_type="best_practice")], conditions, "LONG") is None
    assert filter_.find_match([rule(rule_type="corrective")], conditions, "LONG") is None
    no_adx = MarketConditions(trend_direction="BULLISH", adx=0.0)
    high_adx_rule = rule(adx_bucket="HIGH_ADX")
    assert filter_.find_match([high_adx_rule], no_adx, "LONG") is None
    assert filter_.find_match([rule(adx_bucket=None)], no_adx, "LONG")["rule_id"] == "rule-1"
    assert filter_.find_match([rule(regime="BEARISH")], no_adx, "LONG") is None


def test_filter_rejects_unknown_rule_conditions():
    conditions = MarketConditions(trend_direction="BULLISH", adx=27.0)
    filter_ = LearnedRuleFilter()
    assert filter_.find_match([rule(direction="UNKNOWN")], conditions, "LONG") is None
    assert filter_.find_match([rule(regime="UNKNOWN")], conditions, "LONG") is None
    unknown_condition = MarketConditions(trend_direction="UNKNOWN", adx=0.0)
    assert filter_.find_match([rule(regime="UNKNOWN")], unknown_condition, "LONG") is None


def test_filter_requires_declared_conditions_and_ai_mistake_is_eligible():
    conditions = MarketConditions(trend_direction="BEARISH", adx=18.0)
    filter_ = LearnedRuleFilter()
    missing_scope = rule(regime="", adx_bucket="")
    assert filter_.find_match([missing_scope], conditions, "LONG") is None
    mist = rule(
        rule_id="mist", rule_type="ai_mistake", direction="LONG", regime="BEARISH",
        adx_bucket="LOW_ADX", entry_confidence="HIGH",
    )
    assert filter_.find_match([mist], conditions, "LONG", "HIGH")["rule_id"] == "mist"


def test_reflection_shaped_ai_mistake_matches_confidence_and_non_trending_entry():
    filter_ = LearnedRuleFilter()
    real_rule = {
        "rule_id": "rule_ai_mistake_REGIME_CONTRADICTION|HIGH",
        "text": "HIGH confidence entries ran into a non-trending regime",
        "metadata": {"rule_type": "ai_mistake", "entry_confidence": "HIGH"},
    }
    conditions = MarketConditions(trend_direction="NEUTRAL", adx=27.0, choppiness=55.0)
    assert filter_.find_match([real_rule], conditions, "LONG", "HIGH") == real_rule
    assert filter_.find_match([real_rule], conditions, "SHORT", "HIGH") == real_rule
    assert filter_.find_match([real_rule], conditions, "LONG", "LOW") is None
    trending = MarketConditions(trend_direction="BULLISH", adx=27.0, choppiness=40.0)
    assert filter_.find_match([real_rule], trending, "LONG", "HIGH") is None


async def run_with_rule(enforcement):
    config = make_config(MIN_RR_ENTRY=0.0, LEARNED_RULE_ENFORCEMENT=enforcement)
    brain = mock_brain()
    brain.get_dynamic_thresholds.return_value = {"rr_borderline_min": 0.0}
    brain.vector_memory = MagicMock()
    brain.vector_memory.get_active_rules.return_value = [rule()]
    extractor = mock_extractor()
    extractor.extract_trading_info.return_value = ("BUY", "HIGH", 95.0, 110.0, 0.05, "setup")
    extractor.validate_signal.return_value = True
    statistics = mock_statistics()
    statistics.get_current_capital.return_value = 10000.0
    strategy = TradingStrategy(
        logger=MagicMock(),
        persistence=mock_persistence(),
        brain_service=brain,
        statistics_service=statistics,
        memory_service=MagicMock(),
        risk_manager=RiskManager(logger=MagicMock(), config=config),
        config=config,
        position_extractor=extractor,
        learned_rule_filter=LearnedRuleFilter(),
    )
    decision = await strategy._open_new_position(
        signal="BUY", confidence="HIGH", stop_loss=95.0, take_profit=110.0,
        position_size=0.05, current_price=100.0, symbol="BTC/USDC", reasoning="setup",
        market_conditions=MarketConditions(trend_direction="BULLISH", adx=27.0, atr=0.5),
    )
    return strategy, decision


async def test_shadow_mode_logs_without_blocking():
    strategy, decision = await run_with_rule("shadow")
    assert decision is not None and decision.action == "BUY"
    assert strategy.logger.warning.called
    strategy.brain_service.vector_memory.store_guard_rejection.assert_not_called()


async def test_active_mode_blocks_and_records_learned_rule_event():
    strategy, decision = await run_with_rule("active")
    assert decision is not None and decision.action == "HOLD"
    assert "learned rule" in decision.reasoning
    stored = strategy.brain_service.vector_memory.store_guard_rejection.call_args.kwargs
    assert stored["guard_type"] == "learned_rule"
