from __future__ import annotations

import numpy as np
import pytest

from src.analyzer.pattern_engine.indicator_patterns.macd_patterns import (
    get_macd_histogram_trend_numba,
    macd_histogram_trend_streak_numba,
)
from src.analyzer.pattern_engine.indicator_patterns.rsi_patterns import (
    detect_rsi_overbought_numba,
    detect_rsi_oversold_numba,
)
from src.indicators.momentum.momentum_indicators import macd_numba, rsi_numba
from src.indicators.trend.trend_indicators import adx_numba, supertrend_numba
from src.indicators.volatility.volatility_indicators import atr_numba
from src.utils.indicator_classifier import classify_adx_label, classify_rsi_label

NAN = float("nan")


def candles(*values: float) -> np.ndarray:
    return np.array([float(value) for value in values], dtype=float)


def _ema_reference(values: np.ndarray, length: int) -> np.ndarray:
    ema = np.full(len(values), np.nan)
    alpha = 2 / (length + 1)
    start = length - 1
    while start < len(values) and not np.isfinite(values[start - length + 1:start + 1]).all():
        start += 1
    if start >= len(values):
        return ema
    ema[start] = values[start - length + 1:start + 1].mean()
    for i in range(start + 1, len(values)):
        ema[i] = values[i] * alpha + ema[i - 1] * (1 - alpha)
    return ema


def _wave(length: int = 60) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    steps = np.arange(length, dtype=float)
    base = 100.0 + steps * 0.4 + 3.0 * np.sin(steps / 3.0)
    return base + 1.0, base - 1.0, base + 0.25 * np.cos(steps / 2.0)


def test_rsi_matches_an_independent_wilder_recursion():
    prices = 100 + np.cumsum(np.random.default_rng(3).normal(0, 1.5, 90))
    actual = rsi_numba(prices, 14)

    diffs = np.diff(prices)
    gains = np.maximum(diffs, 0.0)
    losses = np.maximum(-diffs, 0.0)
    expected = np.full(len(prices), np.nan)
    avg_gain = gains[:14].mean()
    avg_loss = losses[:14].mean()
    expected[14] = 100 - 100 / (1 + avg_gain / avg_loss)
    for i in range(14, len(gains)):
        avg_gain = (avg_gain * 13 + gains[i]) / 14
        avg_loss = (avg_loss * 13 + losses[i]) / 14
        expected[i + 1] = 100 - 100 / (1 + avg_gain / avg_loss)

    np.testing.assert_allclose(actual, expected)


def test_atr_percent_scales_and_short_input_stays_nan():
    highs = 110.0 + np.arange(20.0)
    lows = 90.0 + np.arange(20.0)
    closes = 100.0 + np.arange(20.0)

    for mode in ("rma", "sma", "wma", "ema"):
        absolute = atr_numba(highs, lows, closes, 14, mode)
        percent = atr_numba(highs, lows, closes, 14, mode, percent=True)
        assert np.isnan(absolute[:13]).all()
        assert np.isfinite(absolute[13])
        np.testing.assert_allclose(percent[13:], absolute[13:] * 100 / closes[13:])

    assert np.isnan(atr_numba(highs[:10], lows[:10], closes[:10], 14)).all()


def test_macd_warm_up_and_mature_values_match_the_reference():
    prices = 100 + np.cumsum(np.random.default_rng(17).normal(0, 1.0, 300))
    line, signal, histogram = macd_numba(prices)

    assert np.isnan(line[:25]).all() and np.isfinite(line[25])
    assert np.isnan(signal[:26]).all() and np.isfinite(signal[26])
    assert np.isnan(histogram[:26]).all() and np.isfinite(histogram[26])

    reference_line = _ema_reference(prices, 12) - _ema_reference(prices, 26)
    reference_signal = np.full(len(prices), np.nan)
    reference_signal[33] = reference_line[25:34].mean()
    for i in range(34, len(prices)):
        reference_signal[i] = reference_line[i] * 0.2 + reference_signal[i - 1] * 0.8

    np.testing.assert_allclose(line[-1], reference_line[-1], atol=1e-6)
    np.testing.assert_allclose(signal[-1], reference_signal[-1], atol=1e-6)
    np.testing.assert_allclose(histogram[-1], (reference_line - reference_signal)[-1], atol=1e-6)


def test_adx_and_directional_indicators_follow_wilder_smoothing():
    length = 14
    high, low, close = _wave()
    adx, pdi, ndi = adx_numba(high, low, close, length)

    true_range = np.zeros(len(close))
    dm_pos = np.zeros(len(close))
    dm_neg = np.zeros(len(close))
    for i in range(1, len(close)):
        up_move = high[i] - high[i - 1]
        down_move = low[i - 1] - low[i]
        dm_pos[i] = up_move if up_move > down_move and up_move > 0 else 0.0
        dm_neg[i] = down_move if down_move > up_move and down_move > 0 else 0.0
        true_range[i] = max(high[i] - low[i], abs(high[i] - close[i - 1]), abs(low[i] - close[i - 1]))

    def wilder(values: np.ndarray) -> np.ndarray:
        smoothed = np.full(len(values), NAN)
        smoothed[length] = values[1:length + 1].sum()
        for index in range(length + 1, len(values)):
            smoothed[index] = smoothed[index - 1] * (1.0 - 1.0 / length) + values[index]
        return smoothed

    tr14 = wilder(true_range)
    dm_pos14 = wilder(dm_pos)
    dm_neg14 = wilder(dm_neg)
    expected_pdi = 100.0 * dm_pos14 / tr14
    expected_ndi = 100.0 * dm_neg14 / tr14
    expected_dx = 100.0 * np.abs(expected_pdi - expected_ndi) / (expected_pdi + expected_ndi)
    expected_adx = np.full(len(close), NAN)
    expected_adx[length * 2 - 1] = expected_dx[length:length * 2].mean()
    for index in range(length * 2, len(close)):
        expected_adx[index] = (expected_adx[index - 1] * (length - 1) + expected_dx[index]) / length

    np.testing.assert_allclose(pdi[length:], expected_pdi[length:], rtol=1e-10)
    np.testing.assert_allclose(ndi[length:], expected_ndi[length:], rtol=1e-10)
    np.testing.assert_allclose(adx[length * 2 - 1:], expected_adx[length * 2 - 1:], rtol=1e-10)


def test_supertrend_direction_follows_the_trend():
    steps = np.arange(40, dtype=float)
    close = candles(*list(100.0 + 12.0 * np.sin(steps / 5.0) + steps * 0.2))
    high = close + 1.0
    low = close - 1.0

    trend_line, direction = supertrend_numba(high, low, close, 3, 1.0)

    assert np.isnan(trend_line[:2]).all()
    assert np.isfinite(trend_line[2:]).all()
    assert set(np.unique(direction[2:])) <= {-1.0, 1.0}
    assert direction[-1] == 1.0


def test_indicator_classifier_labels():
    assert classify_adx_label(25) == "High ADX"
    assert classify_adx_label(20) == "Medium ADX"
    assert classify_adx_label(19.99) == "Low ADX"
    assert classify_rsi_label(70) == "OVERBOUGHT"
    assert classify_rsi_label(50) == "NEUTRAL"
    assert classify_rsi_label(30) == "OVERSOLD"


def test_macd_histogram_trend_streak():
    rising = candles(*[float(value) for value in range(1, 11)])
    turning = candles(-1.0, -2.0, -3.0, -4.0, 1.0, 2.0, 3.0, 4.0)

    assert get_macd_histogram_trend_numba(rising) == 1
    assert macd_histogram_trend_streak_numba(rising) == 7
    assert get_macd_histogram_trend_numba(turning) == 1
    assert macd_histogram_trend_streak_numba(turning) == 3


def test_rsi_threshold_detectors():
    oversold = candles(*[50.0 - index for index in range(30)])
    overbought = candles(*[50.0 + index for index in range(30)])

    oversold_rsi = rsi_numba(oversold, 14)
    overbought_rsi = rsi_numba(overbought, 14)
    oversold_detected, _, oversold_value = detect_rsi_oversold_numba(oversold_rsi, 30.0)
    overbought_detected, _, overbought_value = detect_rsi_overbought_numba(overbought_rsi, 70.0)

    assert oversold_detected is True and oversold_value < 30.0
    assert overbought_detected is True and overbought_value > 70.0
