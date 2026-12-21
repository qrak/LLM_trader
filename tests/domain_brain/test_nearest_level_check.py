

from unittest.mock import MagicMock

import pytest

from src.analyzer.analysis_context import AnalysisContext
from src.analyzer.analysis_result_processor import AnalysisResultProcessor
from src.analyzer.formatters.level_ladder_formatter import PriceLevelLadderFormatter
from src.analyzer.nearest_level_validator import NearestLevelValidator
from src.utils.format_utils import FormatUtils


def make_context() -> AnalysisContext:
    return AnalysisContext(
        symbol="ETH/USDT",
        timeframe="1h",
        current_price=1474.42,
        technical_data={
            "atr": 15.0,
            "fib_pivot_s1": 1474.08,
            "pivot_s1": 1471.61,
            "basic_support": 1470.0,
            "sma_20": 1474.30,
            "fib_pivot_r1": 1480.86,
            "basic_resistance": 1493.0,
            "sma_200": 1485.0,
        },
    )


def make_validator() -> NearestLevelValidator:
    return NearestLevelValidator(PriceLevelLadderFormatter(FormatUtils()))


def response(side: str, take_profit: float, reasoning: str = "Regime: transitional, choppiness 47") -> dict:
    return {
        "ev_scenarios": [{
            "side": side, "entry_price": 1474.42, "stop_loss": 1494.50,
            "take_profit": take_profit, "size_fraction": 0.02, "p_win": 0.45,
        }],
        "analysis": {"signal": "HOLD", "confidence": 71, "reasoning": reasoning},
    }


def test_tp_skipping_nearest_support_is_recorded():
    result = make_validator().validate(response("SHORT", 1470.0), make_context())

    assert result is not None
    assert result["nearest_support"]["price"] == pytest.approx(1474.08)
    assert result["nearest_resistance"]["price"] == pytest.approx(1480.86)
    assert result["mismatches"] == [{
        "side": "SHORT", "origin": "ev_scenarios", "claimed_tp": 1470.0,
        "nearest": 1474.08, "sources": ["Fibonacci pivot S1 1h (next-candle pivot)"],
    }]


def test_tp_at_nearest_level_is_not_flagged():
    result = make_validator().validate(response("SHORT", 1474.08), make_context())

    assert result is not None and result["mismatches"] == []


def test_indicator_rows_are_not_qualifying_levels():
    result = make_validator().validate(response("LONG", 1490.0), make_context())

    assert result is not None
    assert result["mismatches"][0]["nearest"] == pytest.approx(1480.86)
    assert result["nearest_resistance"]["sources"] == ["Fibonacci pivot R1 1h (next-candle pivot)"]


def test_processor_records_and_logs_mismatch_without_changing_decision():
    processor = AnalysisResultProcessor(
        MagicMock(), MagicMock(), MagicMock(), MagicMock(), MagicMock(), MagicMock(),
        nearest_level_validator=make_validator(),
    )
    processor.context = make_context()
    payload = response("SHORT", 1470.0)

    processor._validate_nearest_levels(payload)

    assert payload["analysis"]["signal"] == "HOLD"
    assert payload["analysis"]["nearest_level_check"]["mismatches"][0]["claimed_tp"] == 1470.0
    assert payload["ev_scenarios"][0]["take_profit"] == 1470.0
    processor.logger.warning.assert_called_once()


def test_refresh_response_text_replaces_stale_social_assessment():
    processor = AnalysisResultProcessor(
        MagicMock(), MagicMock(), MagicMock(), MagicMock(), MagicMock(), MagicMock(),
    )
    result = {
        "analysis": {"signal": "HOLD", "social_sentiment": None},
        "narrative": "1) MARKET: flat.",
        "raw_response": "stale raw response",
    }

    processor.refresh_response_text(result)

    assert result["raw_response"].startswith("1) MARKET: flat.")
    assert '"social_sentiment": null' in result["raw_response"]
    assert "stale raw response" not in result["raw_response"]
