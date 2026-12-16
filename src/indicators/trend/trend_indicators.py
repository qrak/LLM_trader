

import math

import numpy as np
from numba import njit

from src.indicators.overlap import ema_numba
from src.indicators.volatility import atr_numba

from .sar_utils import (
    get_initial_sar_state,
    initialize_sar_arrays,
    update_bearish_sar,
    update_bullish_sar,
)
from .trend_calculation_utils import (
    calculate_band_adjustments,
    calculate_directional_indicators,
    calculate_directional_movement,
    calculate_ichimoku_lines,
    calculate_ichimoku_spans,
    calculate_smoothed_values,
    calculate_vortex_components,
)


@njit(cache=True)
def adx_numba(high: np.ndarray, low: np.ndarray, close: np.ndarray,
              length: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:

    n = len(high)

    tr = np.full(n, np.nan)
    for i in range(1, n):
        tr[i] = max(high[i] - low[i], abs(high[i] - close[i - 1]), abs(low[i] - close[i - 1]))

    dm_pos, dm_neg = calculate_directional_movement(high, low)

    tr14 = calculate_smoothed_values(tr, length)
    dm_pos14 = calculate_smoothed_values(dm_pos, length)
    dm_neg14 = calculate_smoothed_values(dm_neg, length)

    pdi, ndi, dx = calculate_directional_indicators(dm_pos14, dm_neg14, tr14)

    adx = np.full(n, np.nan)
    length_recip = 1 / length

    if length * 2 - 1 < n:
        adx[length * 2 - 1] = np.nanmean(dx[length:length * 2])

    for i in range(length * 2, n):
        if not math.isnan(adx[i - 1]) and not math.isnan(dx[i]):
            adx[i] = ((adx[i - 1] * (length - 1)) + dx[i]) * length_recip

    return adx, pdi, ndi


@njit(cache=True)
def supertrend_numba(high: np.ndarray, low: np.ndarray, close: np.ndarray,
                     length: int = 10, multiplier: float = 3.0) -> tuple[np.ndarray, np.ndarray]:

    n = len(close)
    atr = atr_numba(high, low, close, length)

    hl2 = (high + low) / 2
    upperband = hl2 + multiplier * atr
    lowerband = hl2 - multiplier * atr

    trend = np.full(n, np.nan)
    direction = np.zeros(n)
    started = False

    for i in range(n):
        if math.isnan(atr[i]):
            continue
        upperband[i], lowerband[i] = calculate_band_adjustments(close, upperband, lowerband, i)
        if not started:
            direction[i] = 1 if close[i] >= hl2[i] else -1
            started = True
        elif close[i] > upperband[i - 1]:
            direction[i] = 1
        elif close[i] < lowerband[i - 1]:
            direction[i] = -1
        else:
            direction[i] = direction[i - 1]

        trend[i] = lowerband[i] if direction[i] == 1 else upperband[i]

    return trend, direction

@njit(cache=True)
def ichimoku_cloud_numba(high: np.ndarray, low: np.ndarray,
                         conversion_length: int = 9, base_length: int = 26,
                         lagging_span2_length: int = 52,
                         displacement: int = 26) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:

    conversion_line, base_line = calculate_ichimoku_lines(
        high, low, conversion_length, base_length
    )

    leading_span_a, leading_span_b = calculate_ichimoku_spans(
        high, low, conversion_line, base_line, lagging_span2_length, displacement
    )

    return conversion_line, base_line, leading_span_a, leading_span_b

@njit(cache=True)
def parabolic_sar_numba(high, low, step=0.02, max_step=0.2):

    n = len(high)
    sar, ep, af = initialize_sar_arrays(n)

    trend, sar[0], ep[0], af[0] = get_initial_sar_state(high, low, step)

    for i in range(1, n):
        if trend == 1:
            trend = update_bullish_sar(i, high, low, sar, ep, af, step, max_step)
        else:
            trend = update_bearish_sar(i, high, low, sar, ep, af, step, max_step)

    return sar

@njit(cache=True)
def trix_numba(close, length=18, scalar=100, drift=1):
    n = len(close)
    trix = np.full(n, np.nan)

    ema1 = ema_numba(close, length)
    ema2 = ema_numba(ema1, length)
    ema3 = ema_numba(ema2, length)

    for i in range(length + drift, n):
        if ema3[i - drift] != 0:
            trix[i] = scalar * ((ema3[i] - ema3[i - drift]) / ema3[i - drift])

    return trix


@njit(cache=True)
def vortex_indicator_numba(high, low, close, length):

    n = len(high)
    vi_plus = np.full(n, np.nan)
    vi_minus = np.full(n, np.nan)

    tr, vmp, vmm = calculate_vortex_components(high, low, close)

    if n <= length:
        return vi_plus, vi_minus

    tr_sum = 0.0
    vmp_sum = 0.0
    vmm_sum = 0.0

    for i in range(1, length):
        tr_sum += tr[i]
        vmp_sum += vmp[i]
        vmm_sum += vmm[i]

    for i in range(length, n):
        tr_sum += tr[i]
        vmp_sum += vmp[i]
        vmm_sum += vmm[i]

        if tr_sum != 0:
            vi_plus[i] = vmp_sum / tr_sum
            vi_minus[i] = vmm_sum / tr_sum

        tr_sum -= tr[i - length + 1]
        vmp_sum -= vmp[i - length + 1]
        vmm_sum -= vmm[i - length + 1]

    return vi_plus, vi_minus


@njit(cache=True)
def pfe_numba(close, n, m):

    length = len(close)
    pfe = np.full(length, np.nan)
    p = np.full(length, np.nan)

    if length <= n:
        return pfe

    segment_lengths = np.zeros(length)
    for i in range(1, length):
        diff = close[i] - close[i - 1]
        segment_lengths[i] = np.sqrt(diff * diff + 1.0)

    current_sum = 0.0
    for i in range(1, n + 1):
        current_sum += segment_lengths[i]

    dy = close[n] - close[0]
    numerator = np.sqrt(dy * dy + n * n)

    sign = 1.0 if dy > 0 else (-1.0 if dy < 0 else 0.0)

    if current_sum != 0:
        p[n] = sign * 100 * numerator / current_sum
    else:
        p[n] = 0.0

    for i in range(n + 1, length):
        current_sum += segment_lengths[i] - segment_lengths[i - n]

        dy = close[i] - close[i - n]
        numerator = np.sqrt(dy * dy + n * n)
        sign = 1.0 if dy > 0 else (-1.0 if dy < 0 else 0.0)

        if current_sum > 0:
             p[i] = sign * 100 * numerator / current_sum
        else:
             p[i] = 0.0

    multiplier = 2 / (m + 1)

    start_idx = n
    if not math.isnan(p[start_idx]):
        pfe[start_idx] = p[start_idx]

    for i in range(start_idx + 1, length):
        if not math.isnan(p[i]):
            if math.isnan(pfe[i-1]):
                pfe[i] = p[i]
            else:
                pfe[i] = ((p[i] - pfe[i - 1]) * multiplier) + pfe[i - 1]

    return pfe


@njit(cache=True)
def td_setup_numba(close, length=9):

    n = len(close)
    td_seq = np.full(n, np.nan)
    count = 0

    for i in range(4, n):
        c = close[i]
        c4 = close[i - 4]

        if c > c4:
            count = max(count, 0) + 1
        elif c < c4:
            count = min(count, 0) - 1
        else:
            count = 0

        td_seq[i] = count if abs(count) <= length else 0

    return td_seq
