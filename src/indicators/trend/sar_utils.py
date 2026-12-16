
import numpy as np
from numba import njit


@njit(cache=True)
def initialize_sar_arrays(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:

    sar = np.full(n, np.nan)
    ep = np.full(n, np.nan)
    af = np.full(n, np.nan)
    return sar, ep, af


@njit(cache=True)
def get_initial_sar_state(high: np.ndarray, low: np.ndarray, step: float) -> tuple[int, float, float, float]:

    trend = 1 if high[1] >= high[0] and low[1] >= low[0] else -1

    if trend == 1:
        sar_value = np.min(low[:2])
        ep_value = high[0]
    else:
        sar_value = np.max(high[:2])
        ep_value = low[0]

    return trend, sar_value, ep_value, step


@njit(cache=True)
def _advance_sar(i: int, high: np.ndarray, low: np.ndarray,
                 sar: np.ndarray, ep: np.ndarray, af: np.ndarray,
                 step: float, max_step: float, is_bullish: bool) -> int:

    new_sar = sar[i - 1] + af[i - 1] * (ep[i - 1] - sar[i - 1])

    if is_bullish:
        if i > 1:
            new_sar = min(new_sar, low[i - 1], low[i - 2])
        else:
            new_sar = min(new_sar, low[i - 1])
    elif i > 1:
        new_sar = max(new_sar, high[i - 1], high[i - 2])
    else:
        new_sar = max(new_sar, high[i - 1])

    if is_bullish and low[i] > new_sar:
        sar[i] = new_sar
        if high[i] > ep[i - 1]:
            ep[i] = high[i]
            af[i] = min(af[i - 1] + step, max_step)
        else:
            ep[i] = ep[i - 1]
            af[i] = af[i - 1]
        return 1

    if not is_bullish and high[i] < new_sar:
        sar[i] = new_sar
        if low[i] < ep[i - 1]:
            ep[i] = low[i]
            af[i] = min(af[i - 1] + step, max_step)
        else:
            ep[i] = ep[i - 1]
            af[i] = af[i - 1]
        return -1

    sar[i] = ep[i - 1]
    af[i] = step
    if is_bullish:
        ep[i] = low[i]
        return -1
    ep[i] = high[i]
    return 1


@njit(cache=True)
def update_bullish_sar(i: int, high: np.ndarray, low: np.ndarray,
                      sar: np.ndarray, ep: np.ndarray, af: np.ndarray,
                      step: float, max_step: float) -> int:

    return _advance_sar(i, high, low, sar, ep, af, step, max_step, True)


@njit(cache=True)
def update_bearish_sar(i: int, high: np.ndarray, low: np.ndarray,
                      sar: np.ndarray, ep: np.ndarray, af: np.ndarray,
                      step: float, max_step: float) -> int:

    return _advance_sar(i, high, low, sar, ep, af, step, max_step, False)
