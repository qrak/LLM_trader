

from unittest.mock import MagicMock

import numpy as np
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


@pytest.mark.parametrize(
    "claimed_tp,nearest_level,current_price",
    [
        (0.75061, 0.7506080666666666, 0.74),
        (442.53, 442.5175333333333, 439.0),
    ],
)
def test_tp_rounded_to_claimed_precision_is_not_flagged(claimed_tp, nearest_level, current_price):
    context = make_context()
    context.current_price = current_price
    context.technical_data = {
        "atr": 4.0,
        "fib_pivot_r1": nearest_level,
        "basic_resistance": nearest_level * 1.02,
        "sma_200": nearest_level * 1.01,
    }
    result = make_validator().validate(response("LONG", claimed_tp), context)

    assert result is not None
    assert result["nearest_resistance"]["price"] == pytest.approx(nearest_level)
    assert result["mismatches"] == []


def test_clear_skip_beyond_rounding_tolerance_is_still_flagged():
    context = make_context()
    context.current_price = 439.0
    context.technical_data = {
        "atr": 4.0,
        "fib_pivot_r1": 441.8973333333333,
        "basic_resistance": 445.0,
        "sma_200": 444.0,
    }
    result = make_validator().validate(response("LONG", 442.13), context)

    assert result is not None and len(result["mismatches"]) == 1


def test_ladder_and_validator_share_low_price_level_precision():
    context = make_context()
    context.current_price = 0.04739
    context.technical_data = {
        "atr": 0.0004,
        "retested_support": 0.047355,
        "pivot_point": 0.0474,
        "pivot_s1": 0.0472,
        "basic_support": 0.0470,
        "basic_resistance": 0.048,
    }
    ladder = PriceLevelLadderFormatter(FormatUtils()).format_ladder(context, "1h")

    assert "0.047355 | retested support (120 1h candles)" in ladder
    result = make_validator().validate(response("SHORT", 0.0472), context)
    assert result is not None
    assert result["nearest_support"]["price"] == pytest.approx(0.047355)


def test_indicator_rows_are_not_qualifying_levels():
    result = make_validator().validate(response("LONG", 1490.0), make_context())

    assert result is not None
    assert result["mismatches"][0]["nearest"] == pytest.approx(1480.86)
    assert result["nearest_resistance"]["sources"] == ["Fibonacci pivot R1 1h (next-candle pivot)"]


@pytest.mark.parametrize(
    ("side", "price", "lower", "upper", "target", "exempt"),
    [
        ("SHORT", 0.7726, 0.7535, 0.7757, 0.75795912, True),
        ("SHORT", 0.7726, 0.7535, 0.7757, 0.7583, False),
        ("SHORT", 0.7726, 0.7535, 0.7757, 0.7578, False),
        ("SHORT", 0.7726, 0.7600, 0.7757, 0.75795912, False),
        ("LONG", 0.7550, 0.7535, 0.7757, 0.76964088, True),
        ("LONG", 0.7600, 0.7535, 0.7757, 0.77464088, False),
    ],
)
def test_boundary_fade_range_cap(side, price, lower, upper, target, exempt):
    context = boundary_context(price=price, lower=lower, upper=upper, atr=0.00732044)
    context.technical_data.update(fib_pivot_r1=0.761, fib_pivot_s1=0.7710087)

    result = make_validator().validate(response(side, target), context)

    assert result is not None
    assert (result["mismatches"] == []) is exempt


def test_boundary_fade_target_at_opposite_range_edge_is_not_flagged():
    context = make_context()
    context.current_price = 58.15
    context.technical_data = {
        "atr": 0.609,
        "adx": 21.9,
        "choppiness": 62.82,
        "donchian_lower": 56.49,
        "donchian_upper": 58.33,
        "basic_support": 56.49,
        "basic_resistance": 58.33,
        "fib_pivot_r1": 58.09657,
    }

    result = make_validator().validate(response("SHORT", 56.49), context)

    assert result is not None and result["mismatches"] == []


@pytest.mark.parametrize(("choppiness", "adx"), [(50.0, 30.0), (30.0, 15.0)])
def test_boundary_target_is_flagged_outside_range_regime(choppiness, adx):
    context = make_context()
    context.current_price = 58.15
    context.technical_data = {
        "atr": 0.609,
        "adx": adx,
        "choppiness": choppiness,
        "donchian_lower": 56.49,
        "donchian_upper": 58.33,
        "basic_support": 56.49,
        "basic_resistance": 58.33,
        "fib_pivot_r1": 58.09657,
    }

    result = make_validator().validate(response("SHORT", 56.49), context)

    assert result is not None and len(result["mismatches"]) == 1


def test_boundary_fade_does_not_exempt_a_different_target():
    context = make_context()
    context.current_price = 58.15
    context.technical_data = {
        "atr": 0.609,
        "adx": 21.9,
        "choppiness": 62.82,
        "donchian_lower": 56.49,
        "donchian_upper": 58.33,
        "basic_support": 56.49,
        "basic_resistance": 58.33,
        "fib_pivot_r1": 58.09657,
    }

    result = make_validator().validate(response("SHORT", 57.0), context)

    assert result is not None and len(result["mismatches"]) == 1


def test_processor_records_and_debugs_mismatch_without_changing_decision():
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
    processor.logger.debug.assert_called_once()
    processor.logger.warning.assert_not_called()


def boundary_context(
    *,
    choppiness: float | None = 50.0,
    adx: float | None = 22.0,
    plus_di: float | None = 30.0,
    minus_di: float | None = 20.0,
    price: float = 58.15,
    lower: float = 56.49,
    upper: float = 58.33,
    atr: float = 0.609,
) -> AnalysisContext:
    context = make_context()
    context.current_price = price
    context.technical_data = {
        "atr": atr,
        "adx": adx,
        "plus_di": plus_di,
        "minus_di": minus_di,
        "choppiness": choppiness,
        "basic_support": lower,
        "basic_resistance": upper,
        "donchian_lower": lower,
        "donchian_upper": upper,
        "fib_pivot_r1": 57.0,
    }
    return context


@pytest.mark.parametrize(
    ("choppiness", "adx", "plus_di", "minus_di", "threshold", "exempt"),
    [
        (62.0, 30.0, 30.0, 20.0, 25.0, True),
        (61.81, None, None, None, 25.0, True),
        (61.80, 22.0, 30.0, 25.0, 25.0, True),
        (61.80, 25.0, 30.0, 20.0, 25.0, False),
        (50.0, 22.0, 30.0, 25.0, 25.0, True),
        (50.0, 22.0, 35.0, 25.0, 25.0, True),
        (50.0, 24.999, 35.0, 25.0, 25.0, True),
        (38.19, 22.0, 35.0, 25.0, 25.0, False),
        (38.20, 22.0, 35.0, 25.0, 25.0, True),
        (50.0, 22.0, 30.0, None, 25.0, False),
        (50.0, None, 30.0, 20.0, 25.0, False),
        (50.0, 23.0, 30.0, 20.0, 20.0, False),
        (50.0, 19.0, 30.0, 20.0, 20.0, True),
    ],
)
def test_boundary_fade_matches_the_exhaustive_regime_table(
    choppiness, adx, plus_di, minus_di, threshold, exempt,
):
    context = boundary_context(
        choppiness=choppiness, adx=adx, plus_di=plus_di, minus_di=minus_di
    )
    result = make_validator().validate(
        response("SHORT", 56.49), context, adx_strong_threshold=threshold
    )

    assert result is not None
    assert (result["mismatches"] == []) is exempt


@pytest.mark.parametrize("price,exempt", [(58.03, True), (58.029, False)])
def test_boundary_fade_requires_the_price_within_half_atr_of_the_edge(price, exempt):
    context = boundary_context(
        choppiness=62.0, adx=30.0, upper=58.33, lower=56.49, atr=0.6, price=price
    )
    result = make_validator().validate(response("SHORT", 56.49), context)

    assert result is not None
    assert (result["mismatches"] == []) is exempt


def test_boundary_fade_rejects_price_outside_the_channel():
    context = boundary_context(choppiness=62.0, adx=30.0, price=58.4, upper=58.33)
    result = make_validator().validate(response("SHORT", 56.49), context)

    assert result is not None and len(result["mismatches"]) == 1


def test_donchian_bounds_skip_invalid_alias_from_ladder_and_validator():
    context = boundary_context(choppiness=62.0, adx=30.0)
    context.technical_data["basic_support"] = "N/A"
    context.technical_data["donchian_lower"] = 56.49
    ladder = PriceLevelLadderFormatter(FormatUtils()).format_ladder(context, "1h")

    assert "56.49 | Donchian low (20 1h candles)" in ladder
    result = make_validator().validate(response("SHORT", 56.49), context)
    assert result is not None and result["mismatches"] == []


def test_processor_passes_the_market_adx_threshold_to_the_validator():
    processor = AnalysisResultProcessor(
        MagicMock(), MagicMock(), MagicMock(), MagicMock(), MagicMock(), MagicMock(),
        nearest_level_validator=make_validator(),
    )
    processor.context = boundary_context(choppiness=50.0, adx=23.0, plus_di=30.0, minus_di=20.0)
    payload_at_20 = response("SHORT", 56.49)
    payload_at_25 = response("SHORT", 56.49)

    processor._validate_nearest_levels(payload_at_20, adx_strong_threshold=20.0)
    processor._validate_nearest_levels(payload_at_25, adx_strong_threshold=25.0)

    assert len(payload_at_20["analysis"]["nearest_level_check"]["mismatches"]) == 1
    assert payload_at_25["analysis"]["nearest_level_check"]["mismatches"] == []


def test_ladder_markers_match_the_validator_nearest_levels():
    context = make_context()
    ladder = PriceLevelLadderFormatter(FormatUtils()).format_ladder(context, "1h")
    check = make_validator().validate(response("LONG", 1480.86), context)

    assert check is not None
    assert "1480.86 | Fibonacci pivot R1 1h (next-candle pivot)" in ladder
    assert "[nearest qualifying above live]" in ladder
    assert "1474.08 | Fibonacci pivot S1 1h (next-candle pivot)" in ladder
    assert "[nearest qualifying below live]" in ladder
    assert ladder.count("[nearest qualifying above live]") == 1
    assert ladder.count("[nearest qualifying below live]") == 1
    assert check["nearest_resistance"]["price"] == pytest.approx(1480.86)
    assert check["nearest_support"]["price"] == pytest.approx(1474.08)


def test_center_pivot_is_context_and_fee_uses_both_legs():
    context = make_context()
    context.technical_data["pivot_point"] = 1475.0
    text = make_validator().ladder_formatter.format_ladder(context, "1h", 0.00075)
    assert "1475.00 | classic pivot P" in text
    assert "move minus round-trip fee +0.2868 pp [nearest qualifying above live]" in text


@pytest.mark.parametrize("volume, skip", [(9, True), (10, True), (11, False)])
def test_trend_target_needs_closed_break_with_volume(volume, skip):
    context = make_context()
    context.technical_data.update(choppiness=30, adx=31, plus_di=35, minus_di=15)
    context.ohlcv_candles = np.array([[0, 1460, 1470, 1455, 1465, 10], [1, 1465, 1475, 1460, 1474, volume]])
    check = make_validator().validate(response("LONG", 1493), context, 25)
    assert bool(check["mismatches"]) is skip


def sol_context() -> AnalysisContext:
    context = make_context()
    context.symbol = "SOL/USDT"
    context.current_price = 60.28
    context.technical_data = {
        "atr": 0.396456,
        "choppiness": 59.10,
        "adx": 22.22,
        "plus_di": 21.0,
        "minus_di": 19.95,
        "basic_support": 58.0,
        "basic_resistance": 60.48,
        "donchian_lower": 58.0,
        "donchian_upper": 60.48,
        "fib_pivot_s1": 60.12532666666667,
    }
    return context


def actual_entry(signal: str, take_profit: float) -> dict:
    return {
        "analysis": {
            "signal": signal,
            "entry_price": 60.28,
            "stop_loss": 60.60,
            "take_profit": take_profit,
            "risk_reward_ratio": 2.72,
            "position_size": 0.04,
            "quantity": 6.648846,
            "order_type": "market",
            "reduce_only": False,
        },
        "ev_scenarios": [{
            "side": "SHORT", "entry_price": 60.28, "stop_loss": 60.60,
            "take_profit": take_profit, "size_fraction": 0.04, "p_win": 0.40,
        }],
    }


def test_sol_boundary_fade_is_ineligible_at_unrounded_distance():
    context = sol_context()
    ladder_formatter = make_validator().ladder_formatter
    findings = ladder_formatter.boundary_fade_eligibility(context, 25.0)

    assert findings["SHORT"]["distance_atr"] == pytest.approx(0.2 / 0.396456)
    assert findings["SHORT"]["eligible"] is False
    assert findings["LONG"]["eligible"] is False
    ladder = ladder_formatter.format_ladder(context, "1h", adx_strong_threshold=25.0)
    assert "SHORT boundary fade: NO" in ladder
    assert "distance 0.5045 ATR" in ladder
    assert "+0.5045 ATR" in ladder


def test_processor_forces_hold_when_actual_tp_skips_nearest_without_exception():
    processor = AnalysisResultProcessor(
        MagicMock(), MagicMock(), MagicMock(), MagicMock(), MagicMock(), MagicMock(),
        nearest_level_validator=make_validator(),
    )
    processor.context = sol_context()
    payload = actual_entry("SELL", 59.41)

    processor._validate_nearest_levels(payload, 25.0)

    assert payload["analysis"]["signal"] == "HOLD"
    assert payload["analysis"]["take_profit"] is None
    assert payload["analysis"]["entry_price"] is None
    assert payload["ev_scenarios"][0]["take_profit"] == 59.41
    mismatch = payload["analysis"]["nearest_level_check"]["mismatches"][0]
    assert mismatch["origin"] == "analysis"
    assert mismatch["claimed_tp"] == 59.41
    assert mismatch["nearest"] == pytest.approx(60.12532666666667)
    processor.logger.warning.assert_called_once()


def test_processor_does_not_block_for_an_alternative_scenario_mismatch():
    processor = AnalysisResultProcessor(
        MagicMock(), MagicMock(), MagicMock(), MagicMock(), MagicMock(), MagicMock(),
        nearest_level_validator=make_validator(),
    )
    processor.context = make_context()
    payload = {
        "analysis": {
            "signal": "SELL", "entry_price": 1474.42, "stop_loss": 1494.50,
            "take_profit": 1474.08, "position_size": 0.02, "quantity": 1.0,
        },
        "ev_scenarios": [{
            "side": "SHORT", "entry_price": 1474.42, "stop_loss": 1494.50,
            "take_profit": 1470.0, "size_fraction": 0.02, "p_win": 0.45,
        }],
    }

    processor._validate_nearest_levels(payload)

    assert payload["analysis"]["signal"] == "SELL"
    assert payload["analysis"]["take_profit"] == 1474.08
    assert payload["analysis"]["nearest_level_check"]["mismatches"][0]["origin"] == "ev_scenarios"
    processor.logger.warning.assert_not_called()


def test_processor_keeps_actual_entry_that_uses_eligible_boundary_fade():
    processor = AnalysisResultProcessor(
        MagicMock(), MagicMock(), MagicMock(), MagicMock(), MagicMock(), MagicMock(),
        nearest_level_validator=make_validator(),
    )
    processor.context = boundary_context(
        choppiness=50.0, adx=22.0, plus_di=30.0, minus_di=20.0, price=58.15,
        lower=56.49, upper=58.33, atr=0.609,
    )
    payload = {
        "analysis": {
            "signal": "SELL", "entry_price": 58.15, "stop_loss": 58.35,
            "take_profit": 56.49, "position_size": 0.02, "quantity": 1.0,
        },
    }

    processor._validate_nearest_levels(payload)

    assert payload["analysis"]["signal"] == "SELL"
    assert payload["analysis"]["take_profit"] == 56.49
    assert payload["analysis"]["nearest_level_check"]["mismatches"] == []
    processor.logger.warning.assert_not_called()


def test_processor_keeps_actual_entry_that_uses_trend_waypoint_exception():
    processor = AnalysisResultProcessor(
        MagicMock(), MagicMock(), MagicMock(), MagicMock(), MagicMock(), MagicMock(),
        nearest_level_validator=make_validator(),
    )
    context = make_context()
    context.technical_data.update(choppiness=30, adx=31, plus_di=35, minus_di=15)
    context.ohlcv_candles = np.array([
        [0, 1460, 1470, 1455, 1465, 10], [1, 1465, 1475, 1460, 1474, 11],
    ])
    processor.context = context
    payload = {
        "analysis": {
            "signal": "BUY", "entry_price": 1474.42, "stop_loss": 1455.0,
            "take_profit": 1493.0, "position_size": 0.02, "quantity": 1.0,
        },
    }

    processor._validate_nearest_levels(payload, 25.0)

    assert payload["analysis"]["signal"] == "BUY"
    assert payload["analysis"]["take_profit"] == 1493.0
    assert payload["analysis"]["nearest_level_check"]["mismatches"] == []


@pytest.mark.parametrize("signal", ["UPDATE", "CLOSE", "HOLD"])
def test_processor_leaves_open_position_signals_untouched(signal):
    processor = AnalysisResultProcessor(
        MagicMock(), MagicMock(), MagicMock(), MagicMock(), MagicMock(), MagicMock(),
        nearest_level_validator=make_validator(),
    )
    processor.context = sol_context()
    payload = {"analysis": {
        "signal": signal, "entry_price": 60.28, "stop_loss": 60.60,
        "take_profit": 59.41, "position_size": 0.0,
    }}

    processor._validate_nearest_levels(payload, 25.0)

    assert payload["analysis"]["signal"] == signal
    assert payload["analysis"]["take_profit"] == 59.41
