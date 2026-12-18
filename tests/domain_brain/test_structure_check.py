from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from src.analyzer.analysis_context import AnalysisContext
from src.analyzer.analysis_result_processor import AnalysisResultProcessor
from src.analyzer.formatters.level_ladder_formatter import PriceLevelLadderFormatter
from src.utils.format_utils import FormatUtils
from src.utils.indicator_classifier import classify_swing_structure

PATTERNS = {
    "structure": [
        {"type": "structure_uptrend", "description": "higher highs and higher lows"},
    ],
}


@pytest.mark.parametrize(
    ("patterns", "expected"),
    [
        (PATTERNS, "HIGHER_LOWS"),
        ({"structure": [{"type": "structure_downtrend"}]}, "LOWER_HIGHS"),
        ({"structure": [{"type": "structure_range"}]}, "MIXED"),
        ({"structure": []}, None),
        ({}, None),
        (None, None),
        ({"structure": "junk"}, None),
        ({"structure": [None, {"type": "structure_uptrend"}]}, "HIGHER_LOWS"),
    ],
    ids=["uptrend", "downtrend", "range", "empty", "no-key", "none", "not-a-list", "skips-junk"],
)
def test_swing_structure_classifier_matrix(patterns, expected):

    assert classify_swing_structure(patterns) == expected


def make_processor(patterns: dict) -> AnalysisResultProcessor:

    processor = AnalysisResultProcessor(
        MagicMock(), MagicMock(), MagicMock(), MagicMock(), MagicMock(), MagicMock(),
    )
    processor.context = AnalysisContext(symbol="BTC/USDC", technical_patterns=patterns)
    return processor


def make_ladder_processor() -> AnalysisResultProcessor:

    processor = AnalysisResultProcessor(
        MagicMock(), MagicMock(), MagicMock(), MagicMock(), MagicMock(), MagicMock(),
        level_ladder_formatter=PriceLevelLadderFormatter(FormatUtils()),
    )
    processor.context = AnalysisContext(
        symbol="ETH/USDT",
        timeframe="1h",
        current_price=1369.06,
        technical_data={
            "atr": 16.53,
            "basic_support": 1304.55,
            "basic_resistance": 1414.79,
            "retested_support": 1369.08,
            "sma_20": 1359.98,
            "sma_50": 1377.30,
            "bb_middle": 1359.98,
            "vwap": 1352.17,
            "kc_upper": 1385.24,
            "pivot_r1": 1379.80,
            "pivot_s1": 1358.28,
        },
    )
    return processor


def test_key_level_filter_keeps_only_ladder_levels_with_the_matching_role():
    analysis = {
        "signal": "HOLD",
        "confidence": 66,
        "key_levels": {
            "support": [1369.08, 1359.98, 1352.17, 1304.55],
            "resistance": [1377.30, 1385.24, 1414.79],
        },
    }
    response = {"analysis": analysis}

    make_ladder_processor()._filter_key_levels(response)

    assert response["analysis"]["key_levels"] == {
        "support": [1369.08, 1304.55],
        "resistance": [1414.79],
    }
    assert response["analysis"]["signal"] == "HOLD"
    assert response["analysis"]["confidence"] == 66


def test_key_level_filter_drops_unknown_non_numeric_and_duplicate_values():
    response = {"analysis": {"key_levels": {
        "support": [1369.08, "junk", 999.99, 1369.08, 1358.28],
        "resistance": [1379.8, None, 1414.79],
    }}}
    processor = make_ladder_processor()

    processor._filter_key_levels(response)

    assert response["analysis"]["key_levels"] == {
        "support": [1369.08, 1358.28],
        "resistance": [1379.8, 1414.79],
    }
    assert processor.logger.warning.call_count == 2
    assert "'junk'" in processor.logger.warning.call_args_list[0].args[1]
    assert "None" in processor.logger.warning.call_args_list[1].args[1]


def test_key_level_filter_stays_inactive_without_a_ladder_formatter():
    response = {"analysis": {"key_levels": {"support": [1352.17], "resistance": [1385.24]}}}

    make_processor(PATTERNS)._filter_key_levels(response)

    assert response["analysis"]["key_levels"] == {"support": [1352.17], "resistance": [1385.24]}


def test_a_matching_structure_verdict_is_recorded_as_a_match():

    response = {"analysis": {"signal": "HOLD", "structure": "higher_lows"}}
    processor = make_processor(PATTERNS)

    processor._record_structure_check(response)

    assert response["analysis"]["structure_check"] == {
        "model": "HIGHER_LOWS",
        "computed": "HIGHER_LOWS",
        "match": True,
        "basis": None,
    }
    processor.logger.info.assert_not_called()


def test_a_contradicting_verdict_is_recorded_and_logged_without_touching_the_signal():

    response = {"analysis": {"signal": "HOLD", "structure": "HIGHER_LOWS"}}
    processor = make_processor({"structure": [{"type": "structure_downtrend"}]})

    processor._record_structure_check(response)

    assert response["analysis"]["structure_check"] == {
        "model": "HIGHER_LOWS",
        "computed": "LOWER_HIGHS",
        "match": False,
        "basis": None,
    }
    assert response["analysis"]["signal"] == "HOLD"
    processor.logger.info.assert_called_once()


def test_a_missing_model_verdict_is_recorded_as_unmatched_not_as_agreement():

    response = {"analysis": {"signal": "HOLD"}}

    make_processor(PATTERNS)._record_structure_check(response)

    assert response["analysis"]["structure_check"] == {
        "model": None,
        "computed": "HIGHER_LOWS",
        "match": None,
        "basis": None,
    }


def test_missing_computed_structure_keeps_the_model_value_and_no_verdict():

    response = {"analysis": {"signal": "HOLD", "structure": "HIGHER_LOWS"}}

    make_processor({"structure": []})._record_structure_check(response)

    assert response["analysis"]["structure"] == "HIGHER_LOWS"
    assert response["analysis"]["structure_check"] == {
        "model": "HIGHER_LOWS",
        "computed": None,
        "match": None,
        "basis": None,
    }


def test_the_recorded_verdict_carries_the_detector_basis_so_a_mismatch_reads_as_scale():

    basis = "5-bar pivots over the last 183 closed candles: last swing high 61454.53 vs 60940.0"
    patterns = {
        "structure": [
            {"type": "structure_range", "details": {"last_high": 61454.53, "basis": basis}},
        ],
    }
    response = {"analysis": {"signal": "HOLD", "structure": "HIGHER_LOWS"}}
    processor = make_processor(patterns)

    processor._record_structure_check(response)

    assert response["analysis"]["structure_check"] == {
        "model": "HIGHER_LOWS",
        "computed": "MIXED",
        "match": False,
        "basis": basis,
    }
    assert basis in processor.logger.info.call_args.args


def test_a_payload_without_an_analysis_object_is_left_alone():

    response = {"signal": "HOLD"}

    make_processor(PATTERNS)._record_structure_check(response)

    assert "structure_check" not in response


def test_a_context_without_patterns_records_nothing():

    processor = AnalysisResultProcessor(
        MagicMock(), MagicMock(), MagicMock(), MagicMock(), MagicMock(), MagicMock(),
    )
    processor.context = None
    response = {"analysis": {"signal": "HOLD", "structure": "HIGHER_LOWS"}}

    processor._record_structure_check(response)

    assert "structure_check" not in response["analysis"]
