# AGENTS.md — Indicator library

Scope `src/indicators/`. Root [`AGENTS.md`](../../AGENTS.md) is canonical.

No TA-Lib, no pandas-ta: 65 `@njit(cache=True)` functions across 10 modules, pure Python + Numba. Never add an external TA dependency and never wrap these in a delegation layer — `TechnicalIndicators` exposes each indicator as a direct method, so a new indicator is one `@njit` function plus one method and one `__init__.py` export.

| Module | Dir | Content |
|---|---|---|
| `momentum_indicators.py` | `momentum/` | 12 — RSI, MACD, Stochastic, ROC, Williams %R, TSI, RMI, PPO, Coppock, UO, KST |
| `trend_indicators.py` | `trend/` | 8 — ADX(+DI/-DI), Supertrend, Ichimoku, PSAR, Vortex, TRIX, PFE, TD Setup (setup phase only, no countdown) |
| `trend_calculation_utils.py` | `trend/` | 8 — directional movement/smoothing, Donchian O(1), Ichimoku lines/spans, band adjustments, vortex components |
| `sar_utils.py` | `trend/` | 5 — acceleration factor, SAR stepping |
| `volume_indicators.py` | `volume/` | 10 — MFI, OBV, Net Flow Ratio, PVT, CMF, A/D, Force Index, VWAP, TWAP, CCI |
| `volatility_indicators.py` | `volatility/` | 6 — ATR, Bollinger, Chandelier, Keltner, Donchian, Choppiness |
| `statistical_indicators.py` | `statistical/` | 9 — moments, quantile, entropy, Hurst, regression |
| `support_resistance_indicators.py` | `support_resistance/` | 4 — rolling range, retested levels (3+ touches, ±0.5%, 120 bars), classic and Fibonacci pivots |
| `overlap_indicators.py` | `overlap/` | 2 — SMA, EMA (array inputs, vectorized) |
| `risk_reward.py` | `price/` | 1 — Numba R/R arithmetic shared with `RiskManager` |

Facade in `base/technical_indicators.py`; data holder and timing/CSV wrapper in `base/indicator_base.py` (`calculate_indicator(func, *args, required_length=…)`, optional `save_to_csv`, `measure_time`).

Donchian channels are the rolling-range kernel from `support_resistance_indicators.py` plus a midline: one copy of that loop, never a second. A cross-module import between indicator modules is allowed for a shared kernel (see `overlap` and `statistical` used by `volatility`).

## Function contract

- `@njit(cache=True)` on every indicator; input `np.ndarray` (float64 preferred, int auto-converted), output `np.ndarray` pre-filled with `np.full(n, np.nan)`.
- No Python lists, dicts or object calls in hot loops; `math.nan` / `math.isnan` / `math.inf` are allowed. Return a scalar, a 1D array or a tuple of arrays.
- Single pass over the window: no `np.roll` accumulation, O(N) not O(N×L).

## NaN and first-valid index

Uniform: output pre-filled NaN; `len(data) < length` → all NaN; division guarded (`avg_loss == 0` → RSI 100, CCI 0); input NaN is not handled — `DataFetcher` excludes the incomplete candle upstream and consumers slice to the visible candle count.

First valid bar: rolling windows `length - 1`; Wilder-seeded RSI `length`; RMI `length + momentum - 1`; MACD line `slow - 1`, signal/histogram `slow`; TRIX `length + drift`; Hurst `max_lag + 2`. Supertrend direction is 0 (neutral) before ATR's first valid bar (`length - 1`) and is seeded there from close vs (high + low) / 2; Chandelier exits also start at `length - 1`. Parabolic SAR starts bullish only when bar 1 makes a higher high and a higher low than bar 0, otherwise bearish. `ema_numba` seeds from the first input value (not an SMA); MACD seeds fast/slow EMAs from the mean of the first windows; TSI and PFE have their own SMA/first-value seeds. MACD/TRIX warm-up differs from TA-Lib; mature values match.

## Output invariants

- CCI: single-pass sliding sum; never accumulate with `np.roll`.
- Stochastic: pre-fill NaN before the first valid period; the first %K is never 0.0 from the pre-fill.
- MACD histogram: pre-fill NaN explicitly; 0.0 is never the unset value.
- Bollinger %B: skip values until a full window is available; partial windows are never emitted.

## Isolation

`TechnicalCalculator` uses a separate `TechnicalIndicators` instance for each available series: the configured analysis timeframe and candle limit, daily history (365 requested), weekly history (300 requested). Each holds its own OHLCV arrays — never share an instance across timeframes. Instance arrays exist for both `get_data(ohlcv)` and the later `calculate_indicator`; `get_data` normalizes to float64.

Edge behaviour: zero volume → `np.nan` with downstream fallback; flat price → RSI 100, ADX 0, volatility 0; single candle → all NaN; >1e10 values saturate with no clamp (irrelevant below 10⁶).
