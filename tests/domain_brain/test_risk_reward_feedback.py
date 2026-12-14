

import json
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.analyzer.analysis_result_processor import AnalysisResultProcessor
from src.analyzer.pattern_quality_scorer import PatternQualityScorer
from src.analyzer.prompts.template_manager import TemplateManager
from src.analyzer.risk_reward_validator import RiskRewardValidator
from src.analyzer.trend_validator import TrendValidator
from src.managers.persistence_manager import PersistenceManager
from src.managers.risk_manager import RiskManager
from src.parsing.unified_parser import UnifiedParser
from src.utils.format_utils import FormatUtils
from tests.conftest import make_config


@pytest.mark.asyncio
async def test_bad_hold_ratio_is_corrected_and_reaches_only_next_prompt(tmp_path):
    reply = json.dumps({
        "narrative": (
            "10) POSITION & RISK: flat\n"
            "11) RISK/REWARD: RR_CHECK side=SHORT entry=84380 SL=84750 TP=83726 "
            "reward=654 risk=370 R/R=0.62\n"
            "12) DECISION: HOLD\n13) EXECUTION NOTE: no order"
        ),
        "analysis": {"signal": "HOLD", "confidence": 72,
                     "confluence_factors": {"trend_alignment": 63, "momentum_strength": 71,
                                            "volume_support": 55, "pattern_quality": 67,
                                            "support_resistance_strength": 78},
                     "entry_price": None, "stop_loss": None, "take_profit": None,
                     "risk_reward_ratio": None, "position_size": 0.0,
                     "quantity": 0.0, "order_type": None, "reasoning": "No trade.",
                     "key_levels": {"support": [83726.0], "resistance": [84750.0]},
                     "trend": {"direction": "NEUTRAL", "strength_primary": 20,
                               "strength_daily": 15, "timeframe_alignment": "DIVERGENT"},
                     "symbol": "BTC/USDC", "reduce_only": False, "leverage": 1},
    })
    manager = MagicMock()
    manager.send_prompt = AsyncMock(return_value=reply)
    logger = MagicMock()
    parser = UnifiedParser(logger=logger, format_utils=FormatUtils())
    processor = AnalysisResultProcessor(
        manager, logger, parser, TrendValidator(), PatternQualityScorer(), RiskRewardValidator()
    )
    result = await processor.process_analysis("system", "user")
    assert result["analysis"]["signal"] == "HOLD"
    assert "model reward/risk/R/R 654/370/0.62, computed 654.00/370.00/1.77" in result["rr_feedback"]
    assert "R/R=1.77" in result["raw_response"]
    assert "R/R=0.62" not in result["raw_response"]
    assert parser.validate_trading_response(result)["status"] == "valid"

    persistence = PersistenceManager(logger, data_dir=str(tmp_path / "trading"))
    persistence.save_previous_response(result["raw_response"], prompt="old user prompt")
    loaded = persistence.load_previous_response()
    assert loaded is not None
    template = TemplateManager(cast(Any, make_config()), logger)
    next_prompt = template.build_history_section(previous_response=loaded["response"])
    assert next_prompt.count("### R/R FEEDBACK (previous cycle)") == 1
    assert next_prompt.count("model reward/risk/R/R 654/370/0.62, computed 654.00/370.00/1.77") == 1
    assert "R/R=0.62" not in next_prompt
    persistence.save_previous_response("11) RISK/REWARD: N/A\n```json\n{\"analysis\":{\"signal\":\"HOLD\"}}\n```")
    following_data = persistence.load_previous_response()
    assert following_data is not None
    following = template.build_history_section(previous_response=following_data["response"]
    )
    assert "R/R FEEDBACK" not in following


def test_previous_response_keeps_the_five_earlier_responses_oldest_first(tmp_path):
    persistence = PersistenceManager(MagicMock(), data_dir=str(tmp_path / "trading"))
    assert persistence.load_previous_response() is None
    for cycle in range(8):
        persistence.save_previous_response(f"response {cycle}")
    loaded = persistence.load_previous_response()
    assert loaded is not None
    assert loaded["response"] == "response 7"
    assert [entry["response"] for entry in loaded["earlier_responses"]] == [f"response {n}" for n in range(2, 7)]
    assert all(entry["timestamp"] for entry in loaded["earlier_responses"])


def test_pre_history_file_loads_with_no_earlier_responses(tmp_path):
    persistence = PersistenceManager(MagicMock(), data_dir=str(tmp_path / "trading"))
    persistence.previous_response_file.write_text(
        json.dumps({"response": {"text_analysis": "old"}, "timestamp": "2026-12-04T16:00:00+00:00",
                    "earlier_responses": [{"response": 5}, "junk"]}), encoding="utf-8")
    loaded = persistence.load_previous_response()
    assert loaded is not None
    assert loaded["earlier_responses"] == []
    persistence.save_previous_response("new")
    after = persistence.load_previous_response()
    assert after is not None
    assert [entry["response"] for entry in after["earlier_responses"]] == ["old"]


def test_previous_response_history_is_stamped_with_pair_and_timeframe(tmp_path):
    persistence = PersistenceManager(MagicMock(), data_dir=str(tmp_path / "trading"))
    persistence.save_previous_response("btc cycle", symbol="BTC/USDC", timeframe="4h")
    persistence.save_previous_response("eth cycle", symbol="ETH/USDT", timeframe="1h")
    loaded = persistence.load_previous_response()
    assert loaded is not None
    assert (loaded["symbol"], loaded["timeframe"]) == ("ETH/USDT", "1h")
    stamped = loaded["earlier_responses"][-1]
    assert (stamped["symbol"], stamped["timeframe"]) == ("BTC/USDC", "4h")
    assert stamped["response"] == "btc cycle"


def test_scope_previous_response_keeps_only_the_current_pair(tmp_path):
    persistence = PersistenceManager(MagicMock(), data_dir=str(tmp_path / "trading"))
    persistence.save_previous_response("btc cycle", symbol="BTC/USDC", timeframe="4h")
    persistence.save_previous_response("eth older", symbol="ETH/USDT", timeframe="1h")
    persistence.save_previous_response("eth cycle", symbol="ETH/USDT", timeframe="1h")
    loaded = persistence.load_previous_response()
    assert loaded is not None

    scoped = PersistenceManager.scope_previous_response(loaded, "ETH/USDT", "1h")
    assert scoped is not None
    assert scoped["response"] == "eth cycle"
    assert [entry["response"] for entry in scoped["earlier_responses"]] == ["eth older"]
    assert PersistenceManager.scope_previous_response(loaded, "BTC/USDC", "4h") is None
    assert PersistenceManager.scope_previous_response(loaded, "ETH/USDT", "4h") is None


def test_scope_previous_response_drops_unstamped_legacy_history(tmp_path):
    persistence = PersistenceManager(MagicMock(), data_dir=str(tmp_path / "trading"))
    persistence.previous_response_file.write_text(
        json.dumps({
            "response": {"text_analysis": "old"},
            "timestamp": "2026-12-04T16:00:00+00:00",
            "earlier_responses": [{"response": "legacy", "timestamp": "2026-12-03T16:00:00+00:00"}],
        }), encoding="utf-8")
    loaded = persistence.load_previous_response()
    assert loaded is not None

    scoped = PersistenceManager.scope_previous_response(loaded, "ETH/USDT", "1h")
    assert scoped is not None
    assert scoped["response"] == "old"
    assert scoped["earlier_responses"] == []


@pytest.mark.parametrize("quoted", [0.62, float("nan")])
def test_wrong_trade_ratio_is_corrected_without_changing_the_trade(quoted):
    response = {"analysis": {"signal": "SELL", "entry_price": 84380.0,
                             "stop_loss": 84750.0, "take_profit": 83726.0,
                             "risk_reward_ratio": quoted, "position_size": 0.08,
                             "quantity": 0.01, "order_type": "market"},
                "narrative": "11) RISK/REWARD: 0.62 R/R\n12) DECISION: SELL\n13) EXECUTION NOTE: place order"}
    issues = RiskRewardValidator().validate(response)
    assert issues
    assert response["analysis"]["signal"] == "SELL"
    assert response["analysis"]["quantity"] == 0.01
    assert response["analysis"]["stop_loss"] == 84750.0
    assert response["analysis"]["risk_reward_ratio"] == pytest.approx(654 / 370)
    assert "12) DECISION: SELL" in response["narrative"]
    assert "13) EXECUTION NOTE: place order" in response["narrative"]
    assert "0.62 R/R" not in response["narrative"]
    rendered = AnalysisResultProcessor._render_response_text(response, json.dumps(response))
    parser = UnifiedParser(logger=MagicMock(), format_utils=FormatUtils())
    assert parser.parse_ai_response(rendered)["analysis"]["signal"] == "SELL"


@pytest.mark.parametrize("text", [
    "short to 83726 with SL 84750 gives ~0.62 R/R",
    "hypothetical long to 85257 gives ~0.58 and short ~1.70",
])
def test_unverifiable_ratio_is_removed_and_flagged(text):
    response = {"analysis": {"signal": "HOLD"},
                "narrative": f"11) RISK/REWARD: {text}\n12) DECISION: HOLD"}
    RiskRewardValidator().validate(response)
    assert "unverifiable narrative R/R" in response["rr_feedback"]
    assert text not in response["narrative"]
    assert response["analysis"]["signal"] == "HOLD"


def test_correct_trade_ratio_and_risk_manager_post_clamp_are_distinct():
    response = {"analysis": {"signal": "BUY", "entry_price": 100.0,
                             "stop_loss": 99.5, "take_profit": 102.0, "risk_reward_ratio": 4.0}}
    assert RiskRewardValidator().validate(response) == []
    assert response["analysis"]["risk_reward_ratio"] == 4.0
    risk = RiskManager(MagicMock(), cast(Any, make_config())).calculate_entry_parameters(
        "BUY", current_price=100.0, capital=10000.0, confidence="HIGH",
        stop_loss=99.5, take_profit=102.0, position_size=0.05
    )
    assert risk.stop_loss == pytest.approx(99.0)
    assert risk.rr_ratio == pytest.approx(2.0)


def test_valid_hypothetical_ratio_does_not_emit_feedback():
    response = {"analysis": {"signal": "HOLD"},
                "narrative": "11) RISK/REWARD: RR_CHECK side=SHORT entry=84380 SL=84750 TP=83726 "
                             "reward=654 risk=370 R/R=1.77\n12) DECISION: HOLD"}
    assert RiskRewardValidator().validate(response) == []
    assert "rr_feedback" not in response


@pytest.mark.parametrize(("reward", "risk", "ratio"), [
    (654, 300, 1.77),
    (654, 370, 0.62),
    (600, 370, 1.77),
])
def test_incorrect_hypothetical_components_are_replaced(reward, risk, ratio):
    response = {"analysis": {"signal": "HOLD"},
                "narrative": (f"11) RISK/REWARD: RR_CHECK side=SHORT entry=84380 SL=84750 TP=83726 "
                              f"reward={reward} risk={risk} R/R={ratio}\n12) DECISION: HOLD")}
    assert RiskRewardValidator().validate(response)
    assert "reward=654.00 risk=370.00 R/R=1.77" in response["narrative"]


def test_bad_level_order_rejects_actionable_trade():
    response = {"analysis": {"signal": "LONG", "entry_price": 100,
                             "stop_loss": 105, "take_profit": 110, "risk_reward_ratio": 2.0}}
    RiskRewardValidator().validate(response)
    assert response["analysis"]["signal"] == "HOLD"
    assert "invalid prices" in response["rr_feedback"]


@pytest.mark.asyncio
@pytest.mark.parametrize("reply_shape", ["json_object", "fenced", "fenced_object"])
@pytest.mark.parametrize("signal", ["HOLD", "SELL"])
async def test_rr_feedback_survives_both_response_contracts(tmp_path, reply_shape, signal):
    narrative = (
        "10) POSITION & RISK: flat\n"
        "11) RISK/REWARD: RR_CHECK side=SHORT entry=84380 SL=84750 TP=83726 "
        "reward=654 risk=370 R/R=0.62\n"
        f"12) DECISION: {signal}\n13) EXECUTION NOTE: model recommendation"
    )
    analysis = {
        "signal": signal, "confidence": 64, "entry_price": 84380.0, "stop_loss": 84750.0,
        "take_profit": 83726.0, "risk_reward_ratio": 0.62,
        "quantity": 0.01, "position_size": 0.08, "order_type": "market",
    }
    payload = {"narrative": narrative, "analysis": analysis}
    if reply_shape == "json_object":
        reply = json.dumps(payload)
    elif reply_shape == "fenced_object":
        reply = f"```json\n{json.dumps(payload)}\n```"
    else:
        reply = f"{narrative}\n\n```json\n{json.dumps({'analysis': analysis})}\n```"
    logger = MagicMock()
    manager = MagicMock()
    manager.send_prompt = AsyncMock(return_value=reply)
    parser = UnifiedParser(logger, FormatUtils())
    processor = AnalysisResultProcessor(
        manager, logger, parser, TrendValidator(), PatternQualityScorer(), RiskRewardValidator()
    )

    result = await processor.process_analysis("system", "user")

    assert result["analysis"]["signal"] == signal
    assert result["raw_response"].startswith("R/R validation of previous cycle:")
    assert "10) POSITION & RISK: flat" in result["raw_response"]
    assert "R/R=1.77" in result["raw_response"]
    assert "R/R=0.62" not in result["raw_response"]
    assert f"12) DECISION: {signal}" in result["raw_response"]
    saved_analysis = parser.parse_ai_response(result["raw_response"])["analysis"]
    assert saved_analysis == result["analysis"]
    if signal == "SELL":
        assert saved_analysis["quantity"] == 0.01
        assert saved_analysis["risk_reward_ratio"] == pytest.approx(654 / 370)
        assert "13) EXECUTION NOTE: model recommendation" in result["raw_response"]
    manager.send_prompt.assert_awaited_once()

    persistence = PersistenceManager(logger, data_dir=str(tmp_path / "trading"))
    persistence.save_previous_response(result["raw_response"])
    loaded = persistence.load_previous_response()
    assert loaded is not None
    template = TemplateManager(cast(Any, make_config()), logger)
    next_prompt = template.build_history_section(previous_response=loaded["response"])
    assert next_prompt.count("### R/R FEEDBACK (previous cycle)") == 1
    assert "R/R=0.62" not in next_prompt
    assert f"12) DECISION: {signal}" in next_prompt


@pytest.mark.asyncio
async def test_fenced_entry_with_missing_ratio_is_corrected_without_retry():
    reply = '```json\n{"analysis":{"signal":"SELL","confidence":68,"entry_price":84380,"stop_loss":84750,' \
            '"take_profit":83726,"position_size":0.08,"quantity":0.01}}\n```'
    manager = MagicMock()
    manager.send_prompt = AsyncMock(return_value=reply)
    logger = MagicMock()
    parser = UnifiedParser(logger, FormatUtils())
    processor = AnalysisResultProcessor(
        manager, logger, parser, TrendValidator(), PatternQualityScorer(), RiskRewardValidator()
    )

    result = await processor.process_analysis("system", "user")

    assert result["raw_response"].startswith("R/R validation of previous cycle:")
    analysis = parser.parse_ai_response(result["raw_response"])["analysis"]
    assert analysis["signal"] == "SELL"
    assert analysis["risk_reward_ratio"] == pytest.approx(654 / 370)
    assert result["response_validation"]["status"] == "valid"
    manager.send_prompt.assert_awaited_once()
