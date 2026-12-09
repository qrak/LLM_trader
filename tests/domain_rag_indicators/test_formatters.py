

from unittest.mock import MagicMock

import numpy as np
import pytest

from src.analyzer.formatters.ev_formatter import EVFrameworkFormatter
from src.analyzer.formatters.long_term_formatter import LongTermFormatter
from src.analyzer.formatters.market_formatter import MarketFormatter
from src.analyzer.formatters.technical_formatter import TechnicalFormatter
from src.analyzer.technical_calculator import TechnicalCalculator

PARTIAL_30d = {
    "30d": {
        "metrics": {
            "period": "30d (Partial)",
            "avg_price": 77123.66,
            "lowest_price": 74135.99,
            "highest_price": 79515.00,
            "price_change_percent": 2.08416868,
            "total_volume": 60209.40,
        },
        "indicator_changes": {},
    }
}

FULL_7d = {
    "7d": {
        "metrics": {
            "avg_price": 77311.09,
            "lowest_price": 74922.58,
            "highest_price": 79505.79,
            "price_change_percent": -2.19448997,
            "total_volume": 33472.38,
        },
        "indicator_changes": {},
    }
}

NO_CHANGE_24h = {
    "24h": {
        "metrics": {
            "lowest_price": 100.0,
            "highest_price": 200.0,
            "price_change_percent": None,
            "total_volume": 0,
        },
        "indicator_changes": {},
    }
}


def candles(
    opens: list[float],
    closes: list[float],
    highs: list[float] | None = None,
    lows: list[float] | None = None,
    volumes: list[float] | None = None,
) -> np.ndarray:

    open_array = np.asarray(opens, dtype=float)
    close_array = np.asarray(closes, dtype=float)
    high_array = np.asarray(highs, dtype=float) if highs is not None else open_array + 1.0
    low_array = np.asarray(lows, dtype=float) if lows is not None else open_array - 0.5
    volume_array = (
        np.asarray(volumes, dtype=float) if volumes is not None else np.full(len(open_array), 1000.0)
    )
    timestamps = np.arange(len(open_array)) * 60000
    return np.column_stack((timestamps, open_array, high_array, low_array, close_array, volume_array))


def price_action_context(ohlcv) -> MagicMock:

    context = MagicMock()
    context.current_price = 100.0
    context.ohlcv_candles = ohlcv
    return context


@pytest.fixture
def ev_formatter(config):
    return EVFrameworkFormatter(config)


@pytest.fixture
def market_formatter(format_utils):
    return MarketFormatter(format_utils=format_utils)


@pytest.mark.parametrize(("rate", "expected"), [
    (0.009726, "+0.009726% (longs pay shorts)"),
    (-0.01, "-0.010000% (shorts pay longs)"),
    (0.0, "+0.000000% (no payment at zero)"),
    (None, "Unavailable this cycle. Do not reuse funding from a previous thesis."),
])
def test_funding_section_labels_btc_perpetual_and_provenance(market_formatter, rate, expected):
    funding = None if rate is None else {"funding_rate_percent": rate, "funding_timestamp": 1796329761000}
    section = market_formatter.format_funding_rate(funding)
    assert section.startswith("## BTC Funding — Binance BTCUSDC Perpetual (BTC market context only)")
    assert expected in section
    assert ("UTC" in section) is (rate is not None)
    assert "Annualized" not in section


@pytest.fixture
def technical_formatter(format_utils):
    return TechnicalFormatter(technical_calculator=MagicMock(), format_utils=format_utils)


def test_reference_payoff_prices_and_break_even_include_costs(ev_formatter):
    inputs = ev_formatter.ev_inputs(10000.0, 0.50)
    levels = {"atr": 4.0, "atr_percent": 4.0, "pivot_s1": 98.0, "pivot_r1": 110.0}

    table = ev_formatter.build_payoff_table(inputs, 100.0, levels)

    assert "| LONG | 100 | 96 | 110 | 2.50 | 5% | +3.25 | +10.25 | +17.25 | 30.36% |" in table
    assert "| SHORT | 100 | 110 | 98 | 0.20 | 5% | -30.25 | -24.25 | -18.25 | 85.42% |" in table
    assert "not an entry rule" in table
    assert ev_formatter.build_payoff_table(inputs, 100.0, {"atr": 4.0}) == ""
    assert ev_formatter.build_payoff_table(inputs, float("nan"), levels) == ""
    assert ev_formatter.build_payoff_table(inputs, 100.0, {**levels, "pivot_s1": 101.0}).count("| LONG |") == 1
    assert "| SHORT |" not in ev_formatter.build_payoff_table(inputs, 100.0, {**levels, "pivot_s1": 101.0})


def test_ev_formatter_captures_capital_fee_and_inference_cost(ev_formatter):
    inputs = ev_formatter.ev_inputs(10070.78, 0.011935)

    assert inputs.capital == 10070.78
    assert inputs.fee_percent == 0.00075
    assert inputs.inference_cost_usd == 0.011935


def test_ev_prompt_does_not_present_a_standard_position_as_the_scenario_threshold(ev_formatter):
    section = ev_formatter.build_ev_framework_section(ev_formatter.ev_inputs(10070.78, 0.011935))

    assert "$1.83" not in section
    assert "standard 8%" not in section
    assert "verify that the stated EV" not in section
    assert "Do not report numeric EV" not in section


@pytest.mark.parametrize(
    ("current_capital", "realized_pnl", "realized_pct"),
    [
        (10500.0, "$+500.00", "+5.00%"),
        (9500.0, "$-500.00", "-5.00%"),
        (10000.0, "$+0.00", "+0.00%"),
    ],
    ids=["profit", "loss", "flat"],
)
def test_ev_section_reports_portfolio_status(ev_formatter, current_capital, realized_pnl, realized_pct):
    section = ev_formatter.build_ev_framework_section(ev_formatter.ev_inputs(current_capital))

    assert "## TRADING COSTS" in section
    assert "- Starting Capital: $10,000.00" in section
    assert f"- Current Capital: ${current_capital:,.2f}" in section
    assert f"- Realized P&L: {realized_pnl} ({realized_pct})" in section


def test_ev_section_reports_fee_but_leaves_the_ev_calculation_to_python(ev_formatter):
    section = ev_formatter.build_ev_framework_section(ev_formatter.ev_inputs(10000.0))

    assert "Round-trip trading fee: 0.150% of position notional (0.075% per side)" in section
    for fragment in ("EV", "expected value", "Expected Value", "1.5×", "pass/fail", "Inference cost"):
        assert fragment not in section


def test_ev_section_asks_for_p_win_without_promising_a_score_nobody_computes(ev_formatter):
    section = ev_formatter.build_ev_framework_section(ev_formatter.ev_inputs(10000.0))

    assert "Put the scenario win estimate in ev_scenarios.p_win: the chance of reaching TP before SL." in section
    assert "Base it on confluences, regime and structure." in section
    assert "historical win rate and sample size are not p_win" in section
    assert "scored against the realized outcome" not in section


def test_ev_section_with_zero_inference_cost_is_identical(ev_formatter):
    assert ev_formatter.build_ev_framework_section(ev_formatter.ev_inputs(10000.0, 0.0)) == ev_formatter.build_ev_framework_section(ev_formatter.ev_inputs(10000.0))


def test_ev_section_keeps_inference_cost_out_of_the_prompt(ev_formatter):
    section = ev_formatter.build_ev_framework_section(ev_formatter.ev_inputs(10000.0, 0.50))

    assert "Inference cost" not in section
    assert "$0.5000" not in section
    assert "$2.55" not in section
    assert "EV must exceed" not in section


@pytest.mark.parametrize(
    "bad_cost",
    [-1.0, float("nan"), float("inf"), float("-inf"), None, "x"],
    ids=["negative", "nan", "inf", "negative-inf", "none", "string"],
)
def test_ev_section_treats_invalid_inference_cost_as_zero(ev_formatter, bad_cost):
    assert ev_formatter.build_ev_framework_section(ev_formatter.ev_inputs(10000.0, bad_cost)) == ev_formatter.build_ev_framework_section(ev_formatter.ev_inputs(10000.0))


@pytest.mark.parametrize(
    ("market_metrics", "expected_tokens", "forbidden_tokens"),
    [
        (
            PARTIAL_30d,
            ["30d (Partial):", "Avg$77123.66", "Range$74135.99-79515.00", "Δ↑2.08%", "Vol:60209.40"],
            ["\n30d:"],
        ),
        (
            FULL_7d,
            ["7d:", "Avg$77311.09", "Δ↓2.19%"],
            ["7d (Partial):"],
        ),
        (
            NO_CHANGE_24h,
            ["24h:", "Range$100.00-200.00"],
            ["Δ↑", "Δ↓", "Vol:"],
        ),
    ],
    ids=["partial-period-label", "full-period-label", "no-change-no-volume"],
)
def test_market_period_metrics_renders_label_and_values(
    market_formatter, market_metrics, expected_tokens, forbidden_tokens
):
    result = market_formatter.format_market_period_metrics(market_metrics, "4h")

    for token in expected_tokens:
        assert token in result
    for token in forbidden_tokens:
        assert token not in result


def test_market_period_metrics_names_the_frame_and_the_daily_row(market_formatter):

    frame_only = market_formatter.format_market_period_metrics(FULL_7d, "4h")
    with_daily = market_formatter.format_market_period_metrics(
        {**FULL_7d, "180d": PARTIAL_30d["30d"]}, "4h"
    )
    with_short_history = market_formatter.format_market_period_metrics(
        {**FULL_7d, "90d": PARTIAL_30d["30d"]}, "4h"
    )

    assert frame_only.startswith("## Period Metrics (windows of 4h candles;")
    assert with_daily.startswith(
        "## Period Metrics (windows of 4h candles; the 180d row uses daily candles; Δ per row compares the first and last close inside that window, so N candles span N-1 intervals)\n"
    )
    assert with_short_history.startswith(
        "## Period Metrics (windows of 4h candles; the 90d row uses daily candles; Δ per row compares the first and last close inside that window, so N candles span N-1 intervals)\n"
    )


def test_market_period_metrics_blank_input_contract(market_formatter):

    assert market_formatter.format_market_period_metrics({}, "4h") == ""
    assert market_formatter.format_market_period_metrics({"30d": {}}, "4h") == ""
    assert market_formatter.format_market_period_metrics({"30d": {"metrics": {}}}, "4h") == ""


@pytest.mark.parametrize(
    ("indicator_changes", "expected_tokens"),
    [
        (
            {"rsi_change": 12.5, "macd_line_change": 11.0, "adx_change": 15.0, "stoch_k_change": 13.0},
            ["RSI ↑ 12.50", "MACD ↑ 11.00", "ADX ↑ 15.00", "Stoch ↑ 13.00"],
        ),
        (
            {"rsi_change": -12.5, "macd_line_change": -11.0, "adx_change": -15.0, "stoch_k_change": -13.0},
            ["RSI ↓ 12.50", "MACD ↓ 11.00", "ADX ↓ 15.00", "Stoch ↓ 13.00"],
        ),
        (
            {"rsi_change": 0.05, "macd_line_change": 0.5, "adx_change": 0.2, "stoch_k_change": 0.4},
            [],
        ),
        (
            {"rsi_change": 3.7465774, "macd_line_change": 2.1234567, "adx_change": 3.7465774, "stoch_k_change": 4.5},
            ["RSI ↑ 3.75", "MACD ↑ 2.12", "ADX ↑ 3.75", "Stoch ↑ 4.50"],
        ),
    ],
    ids=["rising-above-thresholds", "falling-above-thresholds", "below-thresholds-omitted", "small-deltas-two-decimals"],
)
def test_market_period_metrics_compresses_indicator_changes(market_formatter, indicator_changes, expected_tokens):
    market_metrics = {"7d": {"metrics": {"avg_price": 100.0}, "indicator_changes": indicator_changes}}

    result = market_formatter.format_market_period_metrics(market_metrics, "4h")

    for token in expected_tokens:
        assert token in result
    if not expected_tokens:
        assert "RSI" not in result
        assert "MACD" not in result
        assert "ADX" not in result
        assert "Stoch" not in result


@pytest.mark.parametrize(
    ("opens", "closes", "volumes", "expected_close_trend", "expected_volume_trend"),
    [
        (
            [100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 106.0, 107.0, 108.0, 109.0],
            [101.0, 102.0, 103.0, 102.0, 105.0, 106.0, 107.0, 106.0, 109.0, 110.0],
            None,
            "↑RISING (8G/2R, +8.9%)",
            "→AT 9-bar average (+0%)",
        ),
        ([100.0] * 10, [100.0] * 10, None, "→FLAT (10G/0R, +0.0%)", "→AT 9-bar average (+0%)"),
        ([110.0] * 10, [100.0 - 2 * i for i in range(10)], None, "↓FALLING (0G/10R, -18.0%)", "→AT 9-bar average (+0%)"),
        (
            [100.0] * 10,
            list(np.linspace(100.0, 200.0, 10)),
            list(np.linspace(1000.0, 2000.0, 10)),
            "↑RISING (10G/0R, +100.0%)",
            "↑ABOVE 9-bar average (+38%)",
        ),
    ],
    ids=["legacy-rising", "flat", "falling", "rising-volume-surge"],
)
def test_price_action_classifies_close_and_volume_trends(
    technical_formatter, opens, closes, volumes, expected_close_trend, expected_volume_trend
):
    context = price_action_context(candles(opens, closes, volumes=volumes))

    result = technical_formatter.format_price_action_section(context, {})

    assert "### Price Action:" in result
    assert "- Price:100.00" in result
    assert f"Close Trend (10 bars): {expected_close_trend}" in result
    assert f"- Volume (last closed candle): {expected_volume_trend}" in result
    assert "(NORMAL)" in result


def test_price_action_volume_trend_uses_the_window_mean_not_two_candles(technical_formatter):

    volumes = [100.0] * 8 + [5000.0, 100.0]
    context = price_action_context(candles([100.0] * 10, [100.0] * 10, volumes=volumes))

    result = technical_formatter.format_price_action_section(context, {})

    assert "- Volume (last closed candle): ↓BELOW 9-bar average (-84%)" in result


def test_price_action_volume_baseline_matches_the_closed_candle_ratio_window(technical_formatter):

    volumes = [4000.0] * 3 + [1000.0] * 21
    context = price_action_context(candles([100.0] * 24, [100.0] * 24, volumes=volumes))

    result = technical_formatter.format_price_action_section(context, {})

    assert "- Volume (last closed candle): →AT 20-bar average (+0%)" in result


def test_price_action_falls_back_on_short_history_and_guards_zero_baselines(technical_formatter):
    fallback = "### Price Action:\n- Price:100.00 | VWAP:N/A (20 bars) TWAP:N/A (20 bars)"

    assert technical_formatter.format_price_action_section(price_action_context(None), {}) == fallback
    assert (
        technical_formatter.format_price_action_section(price_action_context(candles([100.0], [100.0])), {})
        == fallback
    )

    zeroed = candles([0.0] * 5, [0.0] * 5, volumes=[0.0] * 5)
    zero_result = technical_formatter.format_price_action_section(price_action_context(zeroed), {})
    assert "→FLAT (5G/0R, +0.0%)" in zero_result
    assert "→AT 4-bar average (+0%)" in zero_result


@pytest.mark.parametrize(
    ("vwap", "expected"),
    [(98.0, "VWAP:98.00 (20 bars; price +2.04% above)"), (102.0, "VWAP:102.00 (20 bars; price -1.96% below)")],
    ids=["above", "below"],
)
def test_price_action_states_which_side_of_vwap_the_price_is_on(
    technical_formatter, vwap, expected
):
    context = price_action_context(candles([100.0] * 10, [100.0] * 10))

    result = technical_formatter.format_price_action_section(context, {"vwap": vwap})

    assert expected in result


def test_price_action_leaves_vwap_bare_without_a_usable_value(technical_formatter):
    context = price_action_context(candles([100.0] * 10, [100.0] * 10))

    for td in ({}, {"vwap": float("nan")}, {"vwap": 0.0}):
        result = technical_formatter.format_price_action_section(context, td)
        assert "(price " not in result


def test_price_action_reads_the_production_vwap_array_once(technical_formatter):
    context = price_action_context(candles([100.0] * 10, [100.0] * 10))

    result = technical_formatter.format_price_action_section(
        context, {"vwap": np.array([97.0, 98.0])}
    )

    assert "VWAP:98.00 (20 bars; price +2.04% above)" in result
    assert "VWAP:N/A" not in result


def test_price_action_does_not_invent_a_vwap_side(technical_formatter):
    context = price_action_context(candles([100.0] * 10, [100.0] * 10))

    at_vwap = technical_formatter.format_price_action_section(context, {"vwap": 100.0})
    assert "VWAP:100.00 (20 bars; price at VWAP)" in at_vwap

    context.current_price = float("nan")
    without_price = technical_formatter.format_price_action_section(context, {"vwap": 98.0})
    assert "VWAP:98.00" in without_price
    assert "above" not in without_price and "below" not in without_price


def test_price_action_drops_non_finite_candles_before_scoring(technical_formatter):

    nan_close = candles([100.0] * 5, [100.0, 101.0, 102.0, 103.0, float("nan")])
    nan_high = candles(
        [100.0] * 5, [100.0, 101.0, 102.0, 103.0, 104.0], highs=[101.0] * 4 + [float("nan")]
    )

    for ohlcv in (nan_close, nan_high):
        result = technical_formatter.format_price_action_section(price_action_context(ohlcv), {})

        assert "nan" not in result.lower()
        assert "Close Trend (4 bars): ↑RISING (4G/0R, +3.0%)" in result
        assert "(NORMAL)" in result


def test_volume_obv_uses_two_closed_candles_from_the_same_series(technical_formatter):

    for origin in (-18_000.0, 5_000.0):
        section = technical_formatter.format_volume_section(
            {"obv": origin}, {"obv": np.array([origin, origin + 1_714.11])}
        )
        assert "OBV change (last closed candle): +1714.11" in section

    for history in ([np.nan, 1_714.11], [1_000.0, np.inf], [1_714.11]):
        section = technical_formatter.format_volume_section({}, {"obv": np.array(history)})
        assert "OBV change" not in section


def test_closed_candle_volume_ratio_uses_the_previous_bars_only(technical_formatter):

    volumes = [100.0] * 20 + [250.0]
    section = technical_formatter.format_volume_section(
        {}, {}, candles([100.0] * 21, [100.0] * 21, volumes=volumes), "4h"
    )

    assert (
        "- Closed-candle volume ratio: 250.00 / 100.00 mean of the previous 20 closed 4h "
        "candles = 2.50×" in section
    )


def test_closed_candle_volume_ratio_reproduces_the_1300_cycle(technical_formatter):

    volumes = [
        886.5, 408.8, 630.6, 1549.3, 842.8, 338.3, 776.0, 765.8, 1023.4, 1959.3,
        1653.6, 1463.3, 1030.3, 587.3, 438.9, 613.2, 405.3, 288.3, 916.6, 1096.4, 666.4,
    ]
    section = technical_formatter.format_volume_section(
        {}, {}, candles([100.0] * 21, [100.0] * 21, volumes=volumes), "4h"
    )

    assert "666.40 / 883.70 mean of the previous 20 closed 4h candles = 0.75×" in section


def test_closed_candle_volume_ratio_reports_no_baseline_instead_of_a_guess(technical_formatter):

    section = technical_formatter.format_volume_section(
        {}, {}, candles([100.0] * 5, [100.0] * 5, volumes=[1.0, 2.0, 3.0, 4.0, 250.0]), "4h"
    )

    assert "no 20-candle baseline" in section
    assert "×" not in section


def test_closed_candle_volume_ratio_skips_missing_or_non_finite_candles(technical_formatter):

    assert "N/A (no candles)" in technical_formatter.format_volume_section({}, {}, None, "4h")
    assert "N/A (no candles)" in technical_formatter.format_volume_section(
        {}, {}, np.empty((0, 6)), "4h"
    )
    nan_last = [100.0] * 21
    nan_last[-1] = float("nan")
    section = technical_formatter.format_volume_section(
        {}, {}, candles([100.0] * 21, [100.0] * 21, volumes=nan_last), "4h"
    )
    assert "last volume is not finite" in section


def test_technical_prompt_uses_history_only_for_temporal_context(technical_formatter):
    technical_formatter.technical_calculator = TechnicalCalculator()
    ohlcv = candles([100.0] * 30, [120.0] * 30)
    context = price_action_context(ohlcv)
    context.current_price = 105.0
    context.technical_patterns = {}
    context.technical_data = {
        "rsi": 60.0,
        "adx": 25.0,
        "ichimoku_span_a": 110.0,
        "ichimoku_span_b": 108.0,
        "basic_support": 100.0,
        "basic_resistance": 105.0,
        "retested_support": 95.0,
        "retested_resistance": 112.0,
        "donchian_upper": 104.0,
        "donchian_lower": 96.0,
        "pivot_r2": 117.5,
        "fib_pivot_s2": 97.5,
        "sma_20": 80.0,
        "sma_50": 125.0,
        "sma_200": 0.0,
        "atr": 5.0,
    }
    context.technical_history = {
        "rsi": np.linspace(40.0, 60.0, 30),
        "adx": np.linspace(15.0, 25.0, 30),
    }
    result = technical_formatter.format_technical_analysis(context, "4h")

    assert "RSI:60.00 (↑ +7.6 over 12 bars)" in result
    assert "ADX:25.00 (→ +3.8 over 12 bars)" in result
    assert "Ichi:☁️↑" in result
    assert "20:80.00 (close vs SMA: +50.00%)" in result
    assert "50:125.00 (close vs SMA: -4.00%)" in result
    assert "200:" not in result
    assert "[40." not in result
    assert "Distances from live price" in result
    assert "1× ATR stop floor from live price: LONG SL at or below 100.00, SHORT SL at or above 110.00 (ATR 5.00000000)" in result
    assert "Support:100.00 (-5.00; -4.76%; -1.00 ATR)" in result
    assert "Resistance:105.00 (0.00; +0.00%; 0.00 ATR)" in result
    assert "Retested S/R (120 bars): Support:95.00 (-10.00; -9.52%; -2.00 ATR), Resistance:112.00 (+7.00; +6.67%; +1.40 ATR)" in result
    assert "Rolling candle low/high = Donchian (20 bars): Support:100.00 (-5.00; -4.76%; -1.00 ATR), Resistance:105.00 (0.00; +0.00%; 0.00 ATR)" in result
    assert "Donchian (20 bars): U:" not in result
    assert result.count("Retested S/R (120 bars)") == 1
    assert "Live price position in Donchian (20 bars): 112.5%" in result
    assert "R2:117.50 (+12.50; +11.90%; +2.50 ATR)" in result
    assert "S2:97.50 (-7.50; -7.14%; -1.50 ATR)" in result
    assert "R1:N/A" in result
    assert "Classic pivot (derived from the last closed candle's high, low and close, so they describe the next candle rather than the candle that produced them)" in result
    assert "Fibonacci pivot (derived from the last closed candle's high, low and close, so they describe the next candle rather than the candle that produced them)" in result

    context.technical_data["atr"] = float("inf")
    levels = technical_formatter.format_key_levels_section(context.technical_data, context.current_price)
    assert "Support:100.00 (-5.00; -4.76%)" in levels
    assert " ATR)" not in levels
    assert "1× ATR stop floor" not in levels
    invalid_range = {**context.technical_data, "donchian_lower": 104.0}
    assert "Live price position in Donchian" not in technical_formatter.format_key_levels_section(invalid_range, 105.0)
    historical = {"retested_support": 59299.93, "retested_resistance": 60430.81, "atr": 1122.30}
    levels = technical_formatter.format_key_levels_section(historical, 59784.97)
    assert "Support:59299.93 (-485.04; -0.81%; -0.43 ATR)" in levels

    levels = technical_formatter.format_key_levels_section(context.technical_data, None)
    assert "Support:100.00" in levels
    assert "Distances from live price" not in levels
    assert "(-5.00" not in levels


def test_long_term_ichimoku_uses_calculator_daily_keys(format_utils):
    formatter = LongTermFormatter(format_utils=format_utils)
    daily = {
        "daily_ichimoku_conversion": 101.0,
        "daily_ichimoku_base": 102.0,
        "daily_ichimoku_span_a": 103.0,
        "daily_ichimoku_span_b": 104.0,
    }

    section = formatter.format_long_term_analysis(daily, current_price=105.0)

    assert "## Ichimoku Analysis (Daily):" in section
    assert "Tenkan: 101.00" in section
    assert "Kijun: 102.00" in section
    assert "Cloud Position: Above Cloud (Bullish)" in section


@pytest.mark.parametrize("missing", [None, float("nan")], ids=["none", "nan"])
@pytest.mark.parametrize(
    ("key", "partner", "label"),
    [
        ("daily_rsi", None, "Daily RSI"),
        ("daily_macd_line", "daily_macd_signal", "Daily MACD"),
        ("daily_macd_signal", "daily_macd_line", "Daily MACD"),
        ("daily_stoch_k", None, "Daily Stoch"),
        ("daily_adx", None, "Trend Strength"),
        ("daily_ichimoku_conversion", None, "Tenkan"),
        ("daily_ichimoku_base", None, "Kijun"),
        ("daily_ichimoku_span_a", "daily_ichimoku_span_b", "Cloud Position"),
        ("daily_ichimoku_span_b", "daily_ichimoku_span_a", "Cloud Position"),
    ],
    ids=[
        "rsi",
        "macd-line",
        "macd-signal",
        "stoch",
        "adx",
        "tenkan",
        "kijun",
        "cloud-span-a",
        "cloud-span-b",
    ],
)
def test_long_term_formatter_omits_missing_daily_measurements(format_utils, key, partner, label, missing):
    payload = {key: missing}
    if partner is not None:
        payload[partner] = 100.0

    section = LongTermFormatter(format_utils=format_utils).format_long_term_analysis(
        payload, current_price=100.0
    )

    assert label not in section


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ({"daily_rsi": 0.0}, "Daily RSI: 0.00000000 (Oversold)"),
        ({"daily_macd_line": 0.0, "daily_macd_signal": -1.0}, "Daily MACD: 0.00000000 vs signal -1.00000000 (above signal, at zero)"),
        ({"daily_stoch_k": 0.0}, "Daily Stoch: 0.00000000 (Oversold)"),
        ({"daily_adx": 0.0}, "Trend Strength (Daily ADX): 0.00000000 (Weak/No Trend)"),
        ({"daily_ichimoku_conversion": 0.0}, "Tenkan: 0.00000000"),
        ({"daily_ichimoku_base": 0.0}, "Kijun: 0.00000000"),
        (
            {"daily_ichimoku_span_a": 0.0, "daily_ichimoku_span_b": 100.0},
            "Cloud Position: Above Cloud (Bullish)",
        ),
    ],
    ids=["rsi", "macd", "stoch", "adx", "tenkan", "kijun", "cloud"],
)
def test_long_term_formatter_keeps_zero_measurements(format_utils, payload, expected):
    section = LongTermFormatter(format_utils=format_utils).format_long_term_analysis(
        payload, current_price=150.0
    )

    assert expected in section


def test_long_term_formatter_renders_short_daily_history_from_the_calculator(format_utils):
    closes = list(np.linspace(100.0, 120.0, 20))
    ohlcv = candles(
        [close - 0.5 for close in closes],
        closes,
        highs=[close + 1.0 for close in closes],
        lows=[close - 1.0 for close in closes],
    )
    long_term_data = TechnicalCalculator().get_long_term_indicators(ohlcv)

    section = LongTermFormatter(format_utils=format_utils).format_long_term_analysis(
        long_term_data, current_price=120.0
    )

    assert "Daily RSI: 100.00 (Overbought)" in section
    assert "Daily MACD" not in section
    assert "Trend Strength" not in section
    assert "Ichimoku" not in section


def test_long_term_sma_sections_read_the_calculator_sma_dicts(format_utils):
    daily = {"sma_values": {20: 70.0, 200: 80.0}, "volume_sma_values": {20: 12.5}}

    section = LongTermFormatter(format_utils=format_utils).format_long_term_analysis(
        daily, current_price=105.0
    )

    assert "## Simple Moving Averages (Daily):\nSMA20: 70.00 | SMA200: 80.00" in section
    assert "## Volume Moving Averages (Daily):\nVol SMA20: 12.50" in section
    assert "## Price Position vs SMAs (Daily):\nSMA20: 50.00% above | SMA200: 31.25% above" in section


def test_long_term_sma_sections_are_absent_without_the_sma_dicts(format_utils):
    section = LongTermFormatter(format_utils=format_utils).format_long_term_analysis(
        {"daily_rsi": 55.0}, current_price=100.0
    )

    assert "Simple Moving Averages" not in section
    assert "Price Position vs SMAs" not in section


def test_long_term_formatter_renders_the_sma_sections_from_the_calculator(format_utils):
    closes = list(np.linspace(100.0, 200.0, 200))
    ohlcv = candles(
        [close - 0.5 for close in closes],
        closes,
        highs=[close + 1.0 for close in closes],
        lows=[close - 1.0 for close in closes],
    )
    long_term_data = TechnicalCalculator().get_long_term_indicators(ohlcv)

    assert set(long_term_data["sma_values"]) == {20, 50, 100, 200}
    assert {20, 50} <= set(long_term_data["volume_sma_values"])

    section = LongTermFormatter(format_utils=format_utils).format_long_term_analysis(
        long_term_data, current_price=200.0
    )

    assert "## Simple Moving Averages (Daily):" in section
    assert "## Volume Moving Averages (Daily):" in section
    assert "## Price Position vs SMAs (Daily):" in section
    assert "SMA200: 150.00" in section


def test_macro_trend_section_names_the_daily_sma_pair(format_utils):
    payload = {
        "sma_values": {20: 90.0, 50: 102.0, 100: 95.0, 200: 100.0},
        "macro_trend": {"trend_direction": "Bullish", "sma_50_vs_200": "Bullish"},
    }

    section = LongTermFormatter(format_utils=format_utils).format_long_term_analysis(
        payload, current_price=110.0
    )

    assert "## Macro Trend Analysis (daily SMAs; 365D price change):" in section
    assert "Daily 50vs200 SMA: Bullish (SMA50 +2.00% vs SMA200)" in section


def test_macro_trend_section_keeps_the_pair_label_without_sma_values(format_utils):
    section = LongTermFormatter(format_utils=format_utils).format_long_term_analysis(
        {"macro_trend": {"sma_50_vs_200": "Bearish"}}, current_price=110.0
    )

    assert "Daily 50vs200 SMA: Bearish |" in section


def test_daily_sma_distance_keeps_two_decimals(format_utils):
    section = LongTermFormatter(format_utils=format_utils).format_long_term_analysis(
        {"sma_values": {20: 100.0}}, current_price=103.07303384
    )

    assert "SMA20: 3.07% above" in section
    assert "3.07303384" not in section


def test_temporal_delta_names_the_number_of_observations(technical_formatter):
    assert technical_formatter._format_temporal_array(
        {"rsi": np.array([1.0, 2.0, 5.0])}, "rsi", 12, 1
    ) == " (↑ +4.0 over 3 bars)"


@pytest.mark.parametrize(
    ("series", "arrow"),
    [([0.50, 0.70, 0.95], "↑"), ([0.95, 0.60, 0.10], "↓"), ([0.50, 0.51, 0.52], "→")],
)
def test_percent_b_arrow_uses_the_band_fraction_scale(technical_formatter, series, arrow):
    rendered = technical_formatter._format_temporal_array({"bb_percent_b": np.array(series)}, "bb_percent_b", 12, 2)

    assert rendered.startswith(f" ({arrow}")


def test_td_setup_display_names_the_setup_phase(technical_formatter):
    assert technical_formatter._format_td_setup({"td_setup": np.array([1.0, 2.0, np.nan])}) == " | TD Setup:2↑"
    assert technical_formatter._format_td_setup({"td_setup": -9.0}) == " | TD Setup:9↓⚠️"
    assert technical_formatter._format_td_setup({"td_setup": 0.0}) == ""
    assert technical_formatter._format_td_setup({"td_setup": None}) == ""
    assert technical_formatter._format_td_setup({}) == ""


@pytest.mark.parametrize(
    ("line", "signal", "expected"),
    [
        (-120.0, -150.0, "Daily MACD: -120.00 vs signal -150.00 (above signal, below zero)"),
        (80.0, 100.0, "Daily MACD: 80.00 vs signal 100.00 (below signal, above zero)"),
    ],
    ids=["negative-above-signal", "positive-below-signal"],
)
def test_daily_macd_reports_signal_side_and_sign_not_a_trend_word(format_utils, line, signal, expected):
    section = LongTermFormatter(format_utils=format_utils).format_long_term_analysis(
        {"daily_macd_line": line, "daily_macd_signal": signal}, current_price=100.0
    )

    assert expected in section
    assert "Daily MACD: Bullish" not in section


def test_order_book_without_a_timestamp_omits_the_snapshot_line(market_formatter):
    text = market_formatter.format_order_book_depth(
        {"bid_depth": 1.0, "ask_depth": 1.0, "levels_analyzed": 50}, "BTC/USDC", "4h"
    )

    assert "Snapshot Timestamp" not in text
    assert "Unavailable" not in text


def test_the_delta_basis_line_only_promises_deltas_that_are_shown(market_formatter):
    live = {"snapshot_context": {"is_live_snapshot": True}}

    without_delta = market_formatter.format_microstructure_snapshot_notice("BTC/USDC", "4h", live)
    with_delta = market_formatter.format_microstructure_snapshot_notice(
        "BTC/USDC", "4h",
        {**live, "order_book": {"delta_from_previous_snapshot": {"imbalance": 0.12, "bid_depth": 1.5, "ask_depth": -0.7}}},
    )

    assert "no comparable previous snapshot" in without_delta
    assert "Changes compare only against the immediately previous analysis snapshot" not in without_delta
    assert "Changes compare only against the immediately previous analysis snapshot" in with_delta
    assert "no comparable previous snapshot" not in with_delta


def test_the_trading_costs_section_is_protected_from_budget_trimming(ev_formatter):
    from src.utils.prompt_budget import PromptBudgetPolicy

    section = ev_formatter.build_ev_framework_section(ev_formatter.ev_inputs(10000.0))
    header = next(line for line in section.splitlines() if line.startswith("## "))

    assert header in PromptBudgetPolicy.PROTECTED_HEADERS


def test_weekly_200w_distance_uses_the_live_price_and_labels_the_weekly_close(format_utils):
    section = LongTermFormatter(format_utils=format_utils)._format_weekly_macro_section(
        {"trend_direction": "Neutral", "confidence_score": 50, "sma_200w": 68277.14,
         "distance_from_200w_sma_pct": -12.19, "price_above_200w_sma": False},
        current_price=44045.38,
    )

    assert "Distance from 200W SMA 68277.14: live price -35.5%; last closed weekly close -12.2%" in section
    assert "Weekly trend (closed weekly candles only): **Neutral** (Confidence: 50%)" in section
    assert "Live price vs 200W SMA: Below" in section
    assert "Distance from 200W SMA: -12.2%" not in section


def test_weekly_200w_section_without_a_live_price_names_the_weekly_close(format_utils):
    section = LongTermFormatter(format_utils=format_utils)._format_weekly_macro_section(
        {"trend_direction": "Neutral", "confidence_score": 50, "sma_200w": 68277.14,
         "distance_from_200w_sma_pct": -12.19, "price_above_200w_sma": False},
    )

    assert "Distance from 200W SMA 68277.14: last closed weekly close -12.2%" in section
    assert "Last closed weekly close vs 200W SMA: Below" in section
