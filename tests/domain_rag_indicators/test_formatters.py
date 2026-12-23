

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
def ev_formatter(config, format_utils):
    return EVFrameworkFormatter(config, format_utils)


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

    assert "| LONG | 100.00 | 96.00 | 110.00 | 2.50 | 5% | +3.25 | +10.25 | +17.25 | 30.36% |" in table
    assert "| SHORT | 100.00 | 110.00 | 98.00 | 0.20 | 5% | -30.25 | -24.25 | -18.25 | 85.42% |" in table
    assert table.startswith("## PAYOFF TABLE (computed; reference scenarios, see Data Dictionary)")
    assert ev_formatter.build_payoff_table(inputs, 100.0, {"atr": 4.0}) == ""
    assert ev_formatter.build_payoff_table(inputs, float("nan"), levels) == ""
    assert ev_formatter.build_payoff_table(inputs, 100.0, {**levels, "pivot_s1": 101.0}).count("| LONG |") == 1
    assert "| SHORT |" not in ev_formatter.build_payoff_table(inputs, 100.0, {**levels, "pivot_s1": 101.0})


def test_ev_formatter_captures_capital_fee_and_inference_cost(ev_formatter):
    inputs = ev_formatter.ev_inputs(10070.78, 0.011935)

    assert inputs.capital == 10070.78
    assert inputs.fee_percent == 0.00075
    assert inputs.inference_cost_usd == 0.011935


def test_fee_line_states_only_the_fee(ev_formatter):
    line = ev_formatter.build_fee_line(ev_formatter.ev_inputs(10000.0, 0.50))

    assert line == "- Round-trip trading fee: 0.150% of position notional (0.075% per side)"


def test_windows_name_the_candle_count_and_keep_prices_out(market_formatter):
    metrics = {
        "7d": {"metrics": {**FULL_7d["7d"]["metrics"], "data_points": 42, "last_price": 77000.0}},
        "180d": {"metrics": {**PARTIAL_30d["30d"]["metrics"], "period": "180d", "data_points": 180}},
    }

    result = market_formatter.format_market_period_metrics(metrics, "4h")

    assert result.startswith("### Windows (window high and low are rows of the Price Level Ladder)\n")
    assert "- 7d (42 closed 4h candles): close change first->last -2.19% | LAST CLOSE only (not live): 77000.00 at 45% of this window | average close 77311.09" in result
    assert "- 180d (180 closed daily candles): close change first->last +2.08%" in result
    assert "79505.79" not in result and "74922.58" not in result
    assert "RSI" not in result


def test_market_period_metrics_blank_input_contract(market_formatter):

    assert market_formatter.format_market_period_metrics({}, "4h") == ""
    assert market_formatter.format_market_period_metrics({"30d": {}}, "4h") == ""
    assert market_formatter.format_market_period_metrics({"30d": {"metrics": {}}}, "4h") == ""


def test_ticker_range_names_the_live_ticker_as_its_basis(market_formatter):
    result = market_formatter.format_ticker_data(
        {"LAST": 1369.06, "HIGH24HOUR": 1414.79, "LOW24HOUR": 1304.55}, "ETH/USDT",
    )

    assert "- LIVE ticker last position in 24h range: 58.5%" in result


def test_last_candle_reports_the_row_ratio_and_close_trend(technical_formatter):
    volumes = [100.0] * 20 + [250.0]
    ohlcv = candles([100.0] * 21, list(np.linspace(100.0, 110.0, 21)), volumes=volumes)

    line = technical_formatter.format_last_candle(ohlcv, "4h")

    assert line.startswith("### Last Closed Candle (4h)\ntime 1970-01-01 00:20 UTC | open 100.00 | high 101.00 | low 99.50 | close 110.00 | volume 250.00")
    assert "volume vs mean of previous 20 closed 4h candles (100.00) = 2.50x" in line
    assert "close change over last 21 closed 4h candles +10.00% (21 green / 0 red)" in line


def test_low_price_displays_keep_fmt_price_precision(technical_formatter, market_formatter):
    line = technical_formatter.format_last_candle(
        candles([0.04742], [0.04742], highs=[0.04747], lows=[0.04709]), "1h"
    )
    assert "open 0.04742 | high 0.04747 | low 0.04709 | close 0.04742" in line

    ticker = {
        "VWAP": 0.04742, "LAST": 0.04742, "BID": 0.04741, "ASK": 0.04743,
        "HIGH24HOUR": 0.048, "LOW24HOUR": 0.047,
    }
    ticker_text = market_formatter.format_ticker_data(ticker, "DOGE/USDT")
    assert "VWAP (24h): $0.04742" in ticker_text
    assert "Best Bid: $0.04741 | Best Ask: $0.04743" in ticker_text
    assert "24h Range: $0.047 - $0.048" in ticker_text

    metrics = {"24h": {"metrics": {
        "period": "24h", "last_price": 0.04742, "lowest_price": 0.047,
        "highest_price": 0.048, "avg_price": 0.0475, "price_change_percent": 1.0,
    }}}
    windows = market_formatter.format_market_period_metrics(metrics, "1h")
    assert "LAST CLOSE only (not live): 0.04742 at" in windows
    assert "average close 0.0475" in windows


def test_closed_candle_facts_share_rows_validation_and_volume_baseline(technical_formatter):
    rows = candles(
        [100.0] * 21, [100.0] * 21, volumes=[1.0] * 20 + [250.0]
    )

    facts = technical_formatter.closed_candle_facts(rows)

    assert facts == {
        "time": "1970-01-01 00:20 UTC",
        "open": 100.0,
        "high": 101.0,
        "low": 99.5,
        "close": 100.0,
        "volume": 250.0,
        "volume_mean": 1.0,
        "volume_samples": 20,
        "volume_ratio_x": 250.0,
    }
    assert "time 1970-01-01 00:20 UTC" in technical_formatter.format_last_candle(rows, "4h")
    assert technical_formatter.closed_candle_facts(None) is None
    assert technical_formatter.closed_candle_facts(np.zeros((0, 6))) is None


def test_last_candle_reproduces_the_1300_cycle_ratio_and_refuses_a_guess(technical_formatter):
    volumes = [
        886.5, 408.8, 630.6, 1549.3, 842.8, 338.3, 776.0, 765.8, 1023.4, 1959.3,
        1653.6, 1463.3, 1030.3, 587.3, 438.9, 613.2, 405.3, 288.3, 916.6, 1096.4, 666.4,
    ]
    assert "(883.70) = 0.75x" in technical_formatter.format_last_candle(candles([100.0] * 21, [100.0] * 21, volumes=volumes), "4h")
    short = technical_formatter.format_last_candle(candles([100.0] * 5, [100.0] * 5, volumes=[1.0, 2.0, 3.0, 4.0, 250.0]), "4h")
    assert "volume ratio unavailable (no 20-candle baseline)" in short
    assert technical_formatter.format_last_candle(None, "4h") == ""
    nan_last = candles([100.0] * 3, [100.0, 101.0, float("nan")])
    assert "close 101.00" in technical_formatter.format_last_candle(nan_last, "4h")


def technical_context(price: float = 105.0) -> MagicMock:
    context = price_action_context(candles([100.0] * 30, [120.0] * 30))
    context.current_price = price
    context.technical_patterns = {}
    context.technical_data = {
        "rsi": 60.0, "adx": 25.0, "plus_di": 30.0, "minus_di": 18.0, "choppiness": 45.0,
        "cmf": 0.15, "atr": 5.0, "ichimoku_span_a": 110.0, "ichimoku_span_b": 108.0,
        "sma_20": 80.0, "sma_50": 125.0, "sma_200": 0.0, "td_setup": 9.0, "supertrend_direction": -1.0,
    }
    context.technical_history = {
        "rsi": np.linspace(40.0, 60.0, 30),
        "adx": np.linspace(15.0, 25.0, 30),
        "obv": np.array([1000.0, 1714.11]),
    }
    return context


def test_regime_inputs_hold_every_number_the_protocol_needs(technical_formatter):
    context = technical_context()

    block = technical_formatter.format_regime_inputs(context.technical_data, context.technical_history, context.ohlcv_candles, "4h")

    assert "- ADX(14) 4h 25.00 (change over last 12 closed candles +3.79)" in block
    assert "- +DI 30.00 | -DI 18.00 | leading DI: +DI by 12.00 points" in block
    assert "- Choppiness(14) 45.00 (ranging >61.8; 38.2-61.8 transitional band; below 38.2 requires ADX confirmation in Decision Protocol)" in block
    assert "- last close vs SMA20 4h +50.00%" in block
    assert "SMA200 4h" not in block
    assert "- Supertrend(20,3) 4h bearish" in block
    assert "- last close vs Ichimoku cloud 4h: above" in block
    assert "- TD Setup count 9 up (8 or more = exhausted)" in block


def test_indicator_table_has_one_header_and_computed_zones(technical_formatter):
    context = technical_context()

    table = technical_formatter.format_indicators(context.technical_data, context.technical_history, {"rsi": [55.0]}, "4h")
    lines = table.splitlines()

    assert lines[1] == "indicator | now | previous cycle | change over last 12 closed candles | zone (thresholds)"
    assert "RSI(14) | 60.00 | 55.00 | +7.59 | neutral (oversold <30, overbought >70)" in lines
    assert "Chaikin Money Flow(20) | 0.1500 | n/a | n/a | accumulation (distribution <-0.1, accumulation >0.1)" in lines
    assert "ATR(20) | 5.00 | n/a | n/a | " in lines
    assert "OBV (absolute level has an arbitrary origin) | n/a | n/a | n/a | change on last closed candle +714.11" in lines
    assert "↑" not in table and "over 12 bars" not in table


@pytest.mark.parametrize(("value", "zone"), [(29.99, "oversold"), (30.0, "neutral"), (70.0, "neutral"), (70.01, "overbought")])
def test_rsi_zone_matches_its_printed_thresholds(technical_formatter, value, zone):
    table = technical_formatter.format_indicators({"rsi": value}, {}, {}, "4h")

    assert f"| {zone} (oversold <30, overbought >70)" in table


def test_technical_block_orders_candle_regime_and_indicators(technical_formatter):
    text = technical_formatter.format_technical_analysis(technical_context(), "4h", {})

    assert text.index("### Last Closed Candle") < text.index("### Regime Inputs") < text.index("### Indicators")
    assert "### Levels" not in text and "Distances from live price" not in text


def test_higher_timeframe_lines_carry_zones_and_distances_not_prices(format_utils):
    daily = {
        "daily_rsi": 34.64, "daily_stoch_k": 10.0, "daily_macd_line": -120.0, "daily_macd_signal": -150.0,
        "daily_adx": 52.74, "daily_ichimoku_span_a": 103.0, "daily_ichimoku_span_b": 104.0,
        "daily_ichimoku_conversion": 101.0, "sma_values": {20: 100.0, 50: 102.0, 200: 100.0},
        "volume_sma_values": {20: 12.5},
        "macro_trend": {"trend_direction": "Bearish", "sma_50_vs_200": "Bullish", "long_term_price_change_pct": -45.22, "death_cross": True},
    }

    section = LongTermFormatter(format_utils=format_utils).format_long_term_analysis(daily, current_price=103.07303384)

    assert "- RSI(14) daily: 34.64 | zone neutral (oversold <30, overbought >70)" in section
    assert "- Stochastic %K daily: 10.00 | zone oversold (oversold <20, overbought >80)" in section
    assert "- MACD daily: line -120.00 | signal -150.00 | line above signal, below zero" in section
    assert "- ADX(14) daily: 52.74 = very strong trend" in section
    assert "- live price vs SMA20 daily +3.07% | SMA50 daily +1.05% | SMA200 daily +3.07%" in section
    assert "- live price vs Ichimoku cloud daily: inside" in section
    assert "365D price change -45.22% | SMA alignment Mixed | SMA50 daily vs SMA200 daily: Bullish (+2.00%) | death cross detected" in section
    assert "- volume SMA20 daily 12.50" in section
    assert "101.00" not in section and "102.00" not in section


@pytest.mark.parametrize("missing", [None, float("nan")])
def test_higher_timeframe_omits_missing_measurements(format_utils, missing):
    section = LongTermFormatter(format_utils=format_utils).format_long_term_analysis(
        {"daily_rsi": missing, "daily_adx": missing, "daily_macd_line": missing, "daily_macd_signal": 1.0}, current_price=100.0
    )

    assert section == ""


def test_higher_timeframe_renders_short_daily_history_from_the_calculator(format_utils):
    closes = list(np.linspace(100.0, 120.0, 20))
    ohlcv = candles([c - 0.5 for c in closes], closes, highs=[c + 1.0 for c in closes], lows=[c - 1.0 for c in closes])
    section = LongTermFormatter(format_utils=format_utils).format_long_term_analysis(
        TechnicalCalculator().get_long_term_indicators(ohlcv), current_price=120.0
    )

    assert "- RSI(14) daily: 100.00 | zone overbought" in section
    assert "MACD daily" not in section and "ADX(14) daily" not in section


def test_order_book_without_a_timestamp_omits_the_snapshot_line(market_formatter):
    text = market_formatter.format_order_book_depth(
        {"bid_depth": 1.0, "ask_depth": 1.0, "levels_analyzed": 50}, "BTC/USDC", "4h"
    )

    assert "Snapshot Timestamp" not in text
    assert "Unavailable" not in text


def test_the_delta_basis_line_only_promises_deltas_that_are_shown(market_formatter):
    live = {"snapshot_context": {"is_live_snapshot": True}}

    without_delta = market_formatter.format_microstructure_snapshot_notice("4h", live)
    with_delta = market_formatter.format_microstructure_snapshot_notice(
        "4h",
        {**live, "order_book": {"delta_from_previous_snapshot": {"imbalance": 0.12, "bid_depth": 1.5, "ask_depth": -0.7}}},
    )

    assert "no comparable previous snapshot" in without_delta
    assert "Changes compare only against the immediately previous analysis snapshot" not in without_delta
    assert "Changes compare only against the immediately previous analysis snapshot" in with_delta
    assert "no comparable previous snapshot" not in with_delta


def test_the_trading_costs_section_is_protected_from_budget_trimming():
    from src.utils.prompt_budget import PromptBudgetPolicy

    assert "## TRADING COSTS" in PromptBudgetPolicy.PROTECTED_HEADERS


def test_weekly_lines_label_the_live_price_and_the_weekly_close(format_utils):
    weekly = {"trend_direction": "Neutral", "confidence_score": 50, "sma_200w": 68277.14, "distance_from_200w_sma_pct": -12.19}
    formatter = LongTermFormatter(format_utils=format_utils)

    with_price = formatter._format_weekly_macro_section(weekly, current_price=44045.38)
    without_price = formatter._format_weekly_macro_section(weekly)

    assert "- weekly trend (closed weekly candles only): Neutral (confidence 50%)" in with_price
    assert "- vs SMA200 weekly: live price -35.5% | last closed weekly close -12.2%" in with_price
    assert "- vs SMA200 weekly: last closed weekly close -12.2%" in without_price
    assert "68277.14" not in with_price


@pytest.mark.parametrize("timestamp", [float("nan"), float("inf"), 1e30])
def test_last_closed_candle_skips_invalid_timestamp(technical_formatter, timestamp):
    rows = np.array([[1765411200000, 100, 103, 99, 101, 50], [timestamp, 100, 103, 99, 102, 50]])
    assert "close 101.00" in technical_formatter.format_last_candle(rows, "4h")
    assert technical_formatter.format_last_candle(rows[1:], "4h") == ""
