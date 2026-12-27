
import re
from unittest.mock import MagicMock

import pytest

from src.analyzer.formatters.level_ladder_formatter import PriceLevelLadderFormatter


def ladder_context(price: float | None = 48222.46, atr: float | None = 1559.84) -> MagicMock:
    context = MagicMock()
    context.current_price = price
    context.technical_data = {
        "basic_support": 46041.74,
        "basic_resistance": 51087.48,
        "pivot_s3": 46042.81,
        "pivot_r1": 48653.64,
        "pivot_point": 48070.21,
        "fib_pivot_point": 48070.21,
        "sma_20": 48123.34,
        "bb_middle": 48123.34,
        "donchian_lower": 46041.74,
        "donchian_upper": 51087.48,
        "sar": float("nan"),
        "sma_200": 0.0,
        **({"atr": atr} if atr is not None else {}),
    }
    context.market_metrics = {
        "24h": {"metrics": {"highest_price": 51087.48, "lowest_price": 47486.79}},
        "180d": {"metrics": {"period": "180d", "highest_price": 87500.0, "lowest_price": 40787.43}},
    }
    context.long_term_data = {"sma_values": {200: 70292.53}, "daily_ichimoku_base": 54592.51}
    context.weekly_macro_indicators = {"weekly_macro_trend": {"sma_200w": 68409.07}}
    return context


@pytest.fixture
def ladder(format_utils):
    return PriceLevelLadderFormatter(format_utils)


def prices(text: str) -> list[float]:
    return [float(m.group(1)) for m in re.finditer(r"^(\d+\.\d+) \|", text, re.M)]


def test_rows_are_sorted_highest_first_with_the_live_price_in_place(ladder):
    text = ladder.format_ladder(ladder_context(), "4h")
    rows = prices(text)

    assert rows == sorted(rows, reverse=True)
    lines = text.splitlines()
    live = lines.index(">>> live price 48222.46 <<<")
    assert lines[live - 1].startswith("48653.64 |") and lines[live + 1].startswith("48123.34 |")


def test_equal_values_share_one_row_and_near_values_stay_apart(ladder):
    text = ladder.format_ladder(ladder_context(), "4h")

    assert "51087.48 | Donchian high (20 4h candles); 24h high (4h candles) | +2865.02; +5.94%; +1.8367 ATR" in text
    assert "48123.34 | SMA20 4h; Bollinger middle band 4h |" in text
    assert "46042.81 | classic pivot S3 4h (next-candle pivot) |" in text
    assert "46041.74 | Donchian low (20 4h candles) |" in text
    assert text.count("51087.48") == 1


def test_every_source_names_its_timeframe(ladder):
    text = ladder.format_ladder(ladder_context(), "4h")

    assert "70292.53 | SMA200 daily |" in text
    assert "68409.07 | SMA200 weekly |" in text
    assert "54592.51 | Ichimoku Kijun daily |" in text
    assert "87500.00 | 180d high (daily candles) |" in text
    assert "49782.30 | 1x ATR volatility reference for SHORT | +1559.84; +3.23%; +1.0000 ATR" in text


def test_invalid_levels_produce_no_row(ladder):
    text = ladder.format_ladder(ladder_context(), "4h")

    assert "Parabolic SAR" not in text and "SMA200 4h" not in text
    assert "nan" not in text.lower()
    assert "Retested S/R (120 bars): no support or resistance level this cycle" in text


def test_missing_atr_drops_the_atr_column_and_floor_rows(ladder):
    text = ladder.format_ladder(ladder_context(atr=None), "4h")

    assert " ATR" not in text.replace("1x ATR", "")
    assert "SL floor" not in text
    assert "51087.48 | Donchian high (20 4h candles); 24h high (4h candles) | +2865.02; +5.94%" in text


def test_missing_live_price_keeps_levels_without_distances(ladder):
    text = ladder.format_ladder(ladder_context(price=None), "4h")

    assert ">>> live price" not in text
    assert "51087.48 | Donchian high (20 4h candles); 24h high (4h candles)\n" in text
    assert "position inside the Donchian" not in text
    assert "live price unavailable" in text.splitlines()[0]


def test_donchian_position_is_printed_with_its_basis(ladder):
    text = ladder.format_ladder(ladder_context(), "4h")

    assert "Live price position inside the Donchian channel (20 candles): 43.2% (0% = low, 100% = high; not clamped)" in text


@pytest.mark.parametrize("atr", [0.0, -100.0, float("inf")])
def test_invalid_atr_omits_stop_floors_and_atr_distances(ladder, atr):
    text = ladder.format_ladder(ladder_context(atr=atr), "4h")
    assert "SL floor" not in text
    assert " ATR" not in text
    assert "-2180.72" in text


@pytest.mark.parametrize("price", [0.0, -100.0, float("inf")])
def test_invalid_price_keeps_levels_without_distances(ladder, price):
    text = ladder.format_ladder(ladder_context(price=price), "4h")
    assert "live price unavailable" in text
    assert "SL floor" not in text and ">>>" not in text and " ATR" not in text
    assert 46041.74 in prices(text)


def test_zero_retested_support_is_reported_as_missing(ladder):
    context = ladder_context()
    context.technical_data.update(retested_support=0.0, retested_resistance=50000.0)
    assert "no support level this cycle" in ladder.format_ladder(context, "4h")


def test_low_priced_levels_keep_distinct_precision_and_distances(ladder):
    context = ladder_context(price=0.04739, atr=0.0004)
    context.technical_data = {
        "atr": 0.0004,
        "basic_support": 0.0470,
        "retested_support": 0.047355,
        "pivot_point": 0.0474,
        "pivot_s1": 0.0472,
        "donchian_lower": 0.0470,
        "donchian_upper": 0.0480,
    }
    context.market_metrics = {}
    context.long_term_data = {}
    context.weekly_macro_indicators = {}
    text = ladder.format_ladder(context, "1h")

    assert ">>> live price 0.04739 <<<" in text
    assert "0.0474 | classic pivot P 1h (next-candle pivot) | +0.00001; +0.02%; +0.0250 ATR" in text
    assert "0.047355 | retested support (120 1h candles) | -0.000035; -0.07%; -0.0875 ATR" in text


def test_ladder_marks_the_nearest_qualifying_rows_on_both_sides_of_live(ladder):
    text = ladder.format_ladder(ladder_context(), "4h")
    lines = text.splitlines()

    assert any(line.startswith("48653.64 |") and line.endswith(" [nearest qualifying above live]") for line in lines)
    assert any(line.startswith("47486.79 |") and line.endswith(" [nearest qualifying below live]") for line in lines)
    assert not any(line.startswith("51087.48 |") and "nearest qualifying" in line for line in lines)
    assert not any(line.startswith("48123.34 |") and "nearest qualifying" in line for line in lines)
    assert not any(line.startswith("49782.30 |") and "nearest qualifying" in line for line in lines)


def test_missing_live_price_does_not_mark_ladder_rows(ladder):
    text = ladder.format_ladder(ladder_context(price=None), "4h")

    assert "nearest qualifying" not in text


def test_donchian_rows_fall_back_to_valid_alias_when_basic_values_are_invalid(ladder):
    context = ladder_context()
    context.technical_data["basic_support"] = "N/A"
    context.technical_data["basic_resistance"] = None
    context.technical_data["donchian_lower"] = 46041.74
    context.technical_data["donchian_upper"] = 51087.48
    text = ladder.format_ladder(context, "4h")

    assert "51087.48 | Donchian high (20 4h candles); 24h high (4h candles)" in text
    assert "46041.74 | Donchian low (20 4h candles)" in text


def test_boundary_fade_eligibility_for_sol_is_no_on_unrounded_distance(ladder):
    context = ladder_context(price=60.28, atr=0.396456)
    context.technical_data.update(
        choppiness=59.10, adx=22.22, plus_di=21.0, minus_di=19.95,
        basic_support=58.0, donchian_lower=58.0,
        basic_resistance=60.48, donchian_upper=60.48,
        fib_pivot_s1=60.12532666666667,
    )
    text = ladder.format_ladder(context, "1h", adx_strong_threshold=25)

    assert "SHORT boundary fade: NO" in text
    assert "LONG boundary fade: NO" in text
    assert "distance 0.5045 ATR" in text
    assert "+0.5045 ATR" in text


def test_boundary_fade_eligibility_shows_yes_and_no_for_both_sides(ladder):
    context = ladder_context(price=56.60, atr=0.609)
    context.technical_data.update(
        choppiness=50.0, adx=22.0, plus_di=30.0, minus_di=20.0,
        basic_support=56.49, donchian_lower=56.49,
        basic_resistance=58.33, donchian_upper=58.33,
    )
    context.market_metrics = {}
    context.long_term_data = {}
    context.weekly_macro_indicators = {}
    text = ladder.format_ladder(context, "1h", adx_strong_threshold=25)

    assert "LONG boundary fade: YES" in text
    assert "target: Donchian high row" in text
    assert "SHORT boundary fade: NO" in text
    assert "distance 0.1806 ATR" in text


def test_boundary_eligibility_uses_the_supplied_adx_threshold(ladder):
    context = ladder_context(price=56.60, atr=0.609)
    context.technical_data.update(
        choppiness=50.0, adx=22.0, plus_di=30.0, minus_di=20.0,
        basic_support=56.49, donchian_lower=56.49,
        basic_resistance=58.33, donchian_upper=58.33,
    )
    at_25 = ladder.format_ladder(context, "1h", adx_strong_threshold=25)
    at_20 = ladder.format_ladder(context, "1h", adx_strong_threshold=20)

    assert "ADX_STRONG 25" in at_25 and "LONG boundary fade: YES" in at_25
    assert "ADX_STRONG 20" in at_20 and "LONG boundary fade: NO" in at_20
