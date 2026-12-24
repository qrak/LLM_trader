

from datetime import datetime
from typing import Any

import numpy as np

from src.logger.logger import Logger
from src.utils.format_utils import FormatUtils

from .divergence_patterns import (
    detect_bearish_divergence_numba,
    detect_bullish_divergence_numba,
)
from .ma_crossover_patterns import (
    detect_death_cross_numba,
    detect_golden_cross_numba,
    detect_short_term_crossover_numba,
)
from .macd_patterns import (
    detect_macd_crossover_numba,
    detect_macd_zero_cross_numba,
    get_macd_histogram_trend_numba,
    macd_histogram_trend_streak_numba,
)
from .rsi_patterns import (
    detect_rsi_m_top_numba,
    detect_rsi_overbought_numba,
    detect_rsi_oversold_numba,
    detect_rsi_w_bottom_numba,
)
from .stochastic_patterns import (
    detect_stoch_bearish_crossover_numba,
    detect_stoch_bullish_crossover_numba,
    detect_stoch_overbought_numba,
    detect_stoch_oversold_numba,
)
from .structure_patterns import (
    DOUBLE_TOLERANCE,
    PIVOT_WINDOW,
    break_of_structure_numba,
    double_top_bottom_numba,
    find_pivots_numba,
    swing_structure_numba,
)
from .volatility_patterns import (
    BB_SQUEEZE_LOOKBACK,
    BB_SQUEEZE_PERCENTILE,
    bb_squeeze_streak_numba,
    detect_atr_spike_numba,
    detect_bb_squeeze_numba,
    detect_keltner_squeeze_numba,
    detect_volatility_trend_numba,
    volatility_trend_streak_numba,
)
from .volume_patterns import (
    accumulation_distribution_streak_numba,
    detect_accumulation_distribution_numba,
    detect_climax_volume_numba,
    detect_volume_dryup_numba,
    detect_volume_price_divergence_numba,
    detect_volume_spike_numba,
)


class IndicatorPatternEngine:
    def __init__(self, logger: Logger | None = None, format_utils: FormatUtils | None = None):

        self.logger = logger
        self.format_utils = format_utils

    def _format_pattern_time(self, periods_ago: int, index: int, timestamps: list | None) -> str:

        ts_str = f" at {timestamps[index].strftime('%Y-%m-%d %H:%M:%S')} UTC" if (timestamps and 0 <= index < len(timestamps) and isinstance(timestamps[index], datetime)) else ""
        period_str = "now" if periods_ago == 0 else ("1 period ago" if periods_ago == 1 else f"{periods_ago} periods ago")
        return period_str + ts_str

    @staticmethod
    def _bar_label(bars: int) -> str:

        return "bar" if bars == 1 else "bars"

    def detect_patterns(
        self,
        technical_history: dict[str, np.ndarray],
        ohlcv_data: np.ndarray | None = None,
        long_term_sma_values: dict[int, float] | None = None,
        timestamps: list | None = None
    ) -> dict[str, list[dict[str, Any]]]:

        patterns = {
            "rsi": [],
            "macd": [],
            "divergence": [],
            "volatility": [],
            "stochastic": [],
            "ma_crossover": [],
            "volume": [],
            "structure": []
        }

        if ohlcv_data is not None:
            expected_length = len(ohlcv_data)
            for key, arr in technical_history.items():
                if isinstance(arr, np.ndarray) and len(arr) != expected_length:  # noqa: SIM102
                    if self.logger:
                        self.logger.warning("Array length mismatch: %s has %s elements, expected %s. May affect pattern indices.", key, len(arr), expected_length)

        prices = None
        volume = None
        if ohlcv_data is not None and len(ohlcv_data) > 0:
            prices = ohlcv_data[:, 4]
            volume = ohlcv_data[:, 5]

        if "rsi" in technical_history:
            rsi_patterns = self._detect_rsi_patterns(
                technical_history["rsi"],
                prices,
                timestamps
            )
            patterns["rsi"].extend(rsi_patterns)

        if "macd_line" in technical_history and "macd_signal" in technical_history:
            macd_patterns = self._detect_macd_patterns(
                technical_history["macd_line"],
                technical_history["macd_signal"],
                technical_history.get("macd_hist"),
                timestamps
            )
            patterns["macd"].extend(macd_patterns)

        if prices is not None:
            divergence_patterns = self._detect_divergence_patterns(
                prices,
                technical_history,
                timestamps
            )
            patterns["divergence"].extend(divergence_patterns)

        volatility_patterns = self._detect_volatility_patterns(
            technical_history,
            timestamps
        )
        patterns["volatility"].extend(volatility_patterns)

        if "stoch_k" in technical_history and "stoch_d" in technical_history:
            stoch_patterns = self._detect_stochastic_patterns(
                technical_history["stoch_k"],
                technical_history["stoch_d"],
                timestamps
            )
            patterns["stochastic"].extend(stoch_patterns)

        if long_term_sma_values is not None or any(k in technical_history for k in ["sma_20", "sma_50", "sma_200"]):
            ma_patterns = self._detect_ma_crossover_patterns(
                long_term_sma_values if long_term_sma_values is not None else {},
                technical_history,
                timestamps
            )
            patterns["ma_crossover"].extend(ma_patterns)

        if volume is not None and prices is not None:
            volume_patterns = self._detect_volume_patterns(
                volume,
                prices,
                timestamps
            )
            patterns["volume"].extend(volume_patterns)

        if ohlcv_data is not None and len(ohlcv_data) > PIVOT_WINDOW * 4:
            structure_patterns = self._detect_structure_patterns(
                ohlcv_data[:, 2],
                ohlcv_data[:, 3],
                ohlcv_data[:, 4],
                timestamps,
            )
            patterns["structure"].extend(structure_patterns)

        return patterns

    def _pivot_label(self, value: float, index: int, timestamps: list | None) -> str:

        if timestamps and 0 <= index < len(timestamps) and isinstance(timestamps[index], datetime):
            return f"{self._fmt(value)} ({timestamps[index].strftime('%Y-%m-%d %H:%M')} UTC)"
        return self._fmt(value)

    def _detect_structure_patterns(
        self,
        highs: np.ndarray,
        lows: np.ndarray,
        closes: np.ndarray,
        timestamps: list | None = None,
    ) -> list[dict[str, Any]]:

        patterns: list[dict[str, Any]] = []
        last_index = len(closes) - 1

        high_pivots, low_pivots = find_pivots_numba(highs, lows, PIVOT_WINDOW)
        if len(high_pivots) >= 2 and len(low_pivots) >= 2:
            state, last_high, last_low, previous_high, previous_low = swing_structure_numba(
                highs, lows, PIVOT_WINDOW
            )
            if state > 0:
                label, structure = "uptrend", "higher highs and higher lows"
            elif state < 0:
                label, structure = "downtrend", "lower highs and lower lows"
            else:
                label, structure = "range", "a high and a low that disagree with the previous pair"
            basis = (
                f"{PIVOT_WINDOW}-bar pivots over the last {len(closes)} closed candles: "
                f"last swing high {self._pivot_label(last_high, int(high_pivots[-1]), timestamps)} "
                f"{self._compare(float(last_high), float(previous_high))} "
                f"{self._pivot_label(previous_high, int(high_pivots[-2]), timestamps)}, last swing low "
                f"{self._pivot_label(last_low, int(low_pivots[-1]), timestamps)} "
                f"{self._compare(float(last_low), float(previous_low))} "
                f"{self._pivot_label(previous_low, int(low_pivots[-2]), timestamps)}"
            )
            patterns.append({
                "type": f"structure_{label}",
                "description": f"Swing structure: {label} ({structure}) on {basis}",
                "index": int(max(high_pivots[-1], low_pivots[-1])),
                "details": {
                    "last_high": float(last_high),
                    "previous_high": float(previous_high),
                    "last_low": float(last_low),
                    "previous_low": float(previous_low),
                    "basis": basis,
                }
            })

        direction, level, bars_ago = break_of_structure_numba(closes, highs, lows, PIVOT_WINDOW)
        if direction != 0:
            label = "bullish" if direction > 0 else "bearish"
            side = "above the last swing high" if direction > 0 else "below the last swing low"
            patterns.append({
                "type": f"break_of_structure_{label}",
                "description": (
                    f"Break of structure {label}: the last close is {side} at {self._fmt(level)}, "
                    f"{bars_ago} bars after that pivot"
                ),
                "index": last_index - int(bars_ago),
                "details": {"level": float(level), "bars_ago": int(bars_ago)}
            })

        kind, level, bars_ago = double_top_bottom_numba(
            highs, lows, closes, PIVOT_WINDOW, DOUBLE_TOLERANCE
        )
        if kind != 0:
            name = "double_top" if kind > 0 else "double_bottom"
            patterns.append({
                "type": name,
                "description": (
                    f"{name.replace('_', ' ').capitalize()} at {self._fmt(level)} "
                    f"(two swing extremes within 0.5%), {bars_ago} bars ago"
                ),
                "index": last_index - int(bars_ago),
                "details": {"level": float(level), "bars_ago": int(bars_ago)}
            })

        return patterns

    def _fmt(self, value: float) -> str:

        if self.format_utils is not None:
            return self.format_utils.fmt_price(float(value), grouping=False)
        return FormatUtils.fmt_price(float(value), grouping=False)

    @staticmethod
    def _compare(last: float, previous: float) -> str:

        return ">" if last > previous else "<" if last < previous else "="

    def _detect_rsi_patterns(
        self,
        rsi: np.ndarray,
        prices: np.ndarray | None,
        timestamps: list | None
    ) -> list[dict[str, Any]]:

        patterns = []

        is_oversold, periods_ago, rsi_value = detect_rsi_oversold_numba(rsi)
        if is_oversold:
            pattern_index = len(rsi) - 1 - periods_ago
            timestamp_str = self._format_pattern_time(periods_ago, pattern_index, timestamps)

            confidence = min(100, int(50 + (30 - rsi_value) * 2.5))

            patterns.append({
                "type": "rsi_oversold",
                "description": f"RSI oversold at {rsi_value:.2f} {timestamp_str}",
                "index": pattern_index,
                "confidence": confidence,
                "details": {
                    "rsi_value": float(rsi_value),
                    "threshold": 30.0,
                    "periods_ago": int(periods_ago)
                }
            })

        is_overbought, periods_ago, rsi_value = detect_rsi_overbought_numba(rsi)
        if is_overbought:
            pattern_index = len(rsi) - 1 - periods_ago
            timestamp_str = self._format_pattern_time(periods_ago, pattern_index, timestamps)

            confidence = min(100, int(50 + (rsi_value - 70) * 2.5))

            patterns.append({
                "type": "rsi_overbought",
                "description": f"RSI overbought at {rsi_value:.2f} {timestamp_str}",
                "index": pattern_index,
                "confidence": confidence,
                "details": {
                    "rsi_value": float(rsi_value),
                    "threshold": 70.0,
                    "periods_ago": int(periods_ago)
                }
            })

        if prices is not None and len(prices) == len(rsi):
            found, first_idx, second_idx, first_rsi, second_rsi = detect_rsi_w_bottom_numba(
                rsi, prices
            )
            if found:
                patterns.append({
                    "type": "rsi_w_bottom",
                    "description": (
                        "RSI W-Bottom detected (two oversold troughs, the second higher "
                        "in RSI while price makes an equal or lower low)"
                    ),
                    "index": len(rsi) - 1,
                    "details": {
                        "first_rsi": float(first_rsi),
                        "second_rsi": float(second_rsi),
                        "first_idx": int(first_idx),
                        "second_idx": int(second_idx)
                    }
                })

        if prices is not None and len(prices) == len(rsi):
            found, first_idx, second_idx, first_rsi, second_rsi = detect_rsi_m_top_numba(
                rsi, prices
            )
            if found:
                patterns.append({
                    "type": "rsi_m_top",
                    "description": (
                        "RSI M-Top detected (two overbought peaks, the second lower "
                        "in RSI while price makes an equal or higher high)"
                    ),
                    "index": len(rsi) - 1,
                    "details": {
                        "first_rsi": float(first_rsi),
                        "second_rsi": float(second_rsi),
                        "first_idx": int(first_idx),
                        "second_idx": int(second_idx)
                    }
                })

        return patterns

    def _detect_macd_patterns(
        self,
        macd_line: np.ndarray,
        signal_line: np.ndarray,
        macd_hist: np.ndarray | None,
        timestamps: list | None
    ) -> list[dict[str, Any]]:

        patterns = []

        found, is_bullish, periods_ago, macd_val, signal_val = detect_macd_crossover_numba(
            macd_line, signal_line
        )
        if found:
            crossover_type = "bullish" if is_bullish else "bearish"
            pattern_index = len(macd_line) - 1 - periods_ago
            timestamp_str = self._format_pattern_time(periods_ago, pattern_index, timestamps)

            macd_diff = abs(macd_val - signal_val)
            macd_magnitude = abs(macd_val) + 0.0001
            confidence = min(100, int(50 + (macd_diff / macd_magnitude) * 50))

            patterns.append({
                "type": f"macd_{crossover_type}_crossover",
                "description": f"MACD {crossover_type} crossover {timestamp_str}",
                "index": pattern_index,
                "confidence": confidence,
                "details": {
                    "is_bullish": is_bullish,
                    "macd_value": float(macd_val),
                    "signal_value": float(signal_val),
                    "periods_ago": int(periods_ago)
                }
            })

        found, is_bullish, periods_ago, macd_val = detect_macd_zero_cross_numba(macd_line)
        if found:
            cross_type = "bullish" if is_bullish else "bearish"
            pattern_index = len(macd_line) - 1 - periods_ago
            timestamp_str = self._format_pattern_time(periods_ago, pattern_index, timestamps)
            patterns.append({
                "type": f"macd_{cross_type}_zero_cross",
                "description": f"MACD {cross_type} zero-line cross {timestamp_str}",
                "index": pattern_index,
                "details": {
                    "is_bullish": is_bullish,
                    "macd_value": float(macd_val),
                    "periods_ago": int(periods_ago)
                }
            })

        if macd_hist is not None:
            hist_trend = get_macd_histogram_trend_numba(macd_hist)
            if hist_trend != 0:
                trend_name = "increasing" if hist_trend > 0 else "decreasing"
                trend_label = "majority-up" if hist_trend > 0 else "majority-down"
                bars = macd_histogram_trend_streak_numba(macd_hist)
                pattern_index = len(macd_hist) - 1
                timestamp_str = self._format_pattern_time(0, pattern_index, timestamps)
                patterns.append({
                    "type": f"macd_histogram_{trend_name}",
                    "description": (
                        f"MACD histogram {trend_label} for {bars} "
                        f"{self._bar_label(bars)} {timestamp_str}"
                    ),
                    "index": pattern_index,
                    "details": {
                        "trend": int(hist_trend),
                        "current_hist": float(macd_hist[-1]),
                        "bars_in_state": int(bars),
                        "periods_ago": 0
                    }
                })

        return patterns

    def _create_divergence_pattern(
        self,
        pattern_type: str,
        indicator_name: str,
        is_bullish: bool,
        first_idx: int,
        second_idx: int,
        first_p: float,
        second_p: float,
        first_i: float,
        second_i: float,
        timestamps: list | None,
        data_length: int = 0
    ) -> dict[str, Any]:

        if data_length > 0:
            periods_ago = data_length - 1 - second_idx
        else:
            periods_ago = (len(timestamps) - 1 - second_idx) if timestamps else 0

        timestamp_str = self._format_pattern_time(periods_ago, second_idx, timestamps)
        if is_bullish:
            if indicator_name == "rsi":
                description = f"RSI Bullish Divergence: Price lower low (${second_p:.2f}), RSI higher low ({second_i:.2f}) {timestamp_str}"
            else:
                description = f"MACD Bullish Divergence: Price lower low, MACD higher low {timestamp_str}"
        elif indicator_name == "rsi":
            description = f"RSI Bearish Divergence: Price higher high (${second_p:.2f}), RSI lower high ({second_i:.2f}) {timestamp_str}"
        else:
            description = f"MACD Bearish Divergence: Price higher high, MACD lower high {timestamp_str}"
        price_diff_pct = abs((second_p - first_p) / first_p * 100) if first_p != 0 else 0
        confidence = min(100, int(50 + price_diff_pct * 5))
        return {
            "type": pattern_type,
            "description": description,
            "index": second_idx,
            "confidence": confidence,
            "details": {
                "indicator": indicator_name,
                "first_price": float(first_p),
                "second_price": float(second_p),
                "first_indicator": float(first_i),
                "second_indicator": float(second_i),
                "first_idx": int(first_idx),
                "second_idx": int(second_idx),
                "periods_ago": periods_ago
            }
        }

    def _detect_divergence_patterns(
        self,
        prices: np.ndarray,
        technical_history: dict[str, np.ndarray],
        timestamps: list | None
    ) -> list[dict[str, Any]]:

        patterns = []
        data_length = len(prices)

        for key, name in [("rsi", "rsi"), ("macd_line", "macd")]:
            if key not in technical_history:
                continue
            ind = technical_history[key]
            for is_bullish, detector_fn, ptype in [
                (True, detect_bullish_divergence_numba, f"{name}_bullish_divergence"),
                (False, detect_bearish_divergence_numba, f"{name}_bearish_divergence"),
            ]:
                found, first_idx, second_idx, first_p, second_p, first_i, second_i = detector_fn(prices, ind)
                if found:
                    patterns.append(self._create_divergence_pattern(
                        ptype, name, is_bullish, first_idx, second_idx, first_p,
                        second_p, first_i, second_i, timestamps, data_length
                    ))

        return patterns

    def _detect_volatility_patterns(
        self,
        technical_history: dict[str, np.ndarray],
        timestamps: list | None
    ) -> list[dict[str, Any]]:

        patterns = []

        if "atr" in technical_history:
            atr = technical_history["atr"]
            found, _, current_atr, avg_atr = detect_atr_spike_numba(atr)
            if found:
                pattern_index = len(atr) - 1
                timestamp_str = self._format_pattern_time(0, pattern_index, timestamps)
                spike_ratio = current_atr / avg_atr if avg_atr != 0 else 1.0
                confidence = min(100, int(25 + spike_ratio * 25))
                patterns.append({
                    "type": "atr_spike",
                    "description": f"ATR spike detected: {current_atr:.4f} vs avg {avg_atr:.4f} {timestamp_str}",
                    "index": pattern_index,
                    "confidence": confidence,
                    "details": {
                        "current_atr": float(current_atr),
                        "average_atr": float(avg_atr),
                        "spike_ratio": float(spike_ratio),
                        "periods_ago": 0
                    }
                })

            vol_trend = detect_volatility_trend_numba(atr)
            if vol_trend != 0:
                trend_name = "increasing" if vol_trend > 0 else "decreasing"
                bars = volatility_trend_streak_numba(atr)
                pattern_index = len(atr) - 1
                timestamp_str = self._format_pattern_time(0, pattern_index, timestamps)
                confidence = 65
                patterns.append({
                    "type": f"volatility_{trend_name}",
                    "description": (
                        f"Volatility {trend_name} for {bars} "
                        f"{self._bar_label(bars)} {timestamp_str}"
                    ),
                    "index": pattern_index,
                    "confidence": confidence,
                    "details": {
                        "trend": int(vol_trend),
                        "current_atr": float(atr[-1]),
                        "bars_in_state": int(bars),
                        "periods_ago": 0
                    }
                })

        if "bb_upper" in technical_history and "bb_lower" in technical_history:
            bb_upper = technical_history["bb_upper"]
            bb_lower = technical_history["bb_lower"]
            found, current_width, percentile_width, width_percentile = detect_bb_squeeze_numba(
                bb_upper, bb_lower
            )
            if found:
                bars = bb_squeeze_streak_numba(bb_upper, bb_lower)
                pattern_index = len(bb_upper) - 1
                timestamp_str = self._format_pattern_time(0, pattern_index, timestamps)
                confidence = round(max(0.0, min(100.0, 100.0 - width_percentile)))
                patterns.append({
                    "type": "bb_squeeze",
                    "description": (
                        f"Bollinger Band squeeze for {bars} {self._bar_label(bars)} "
                        f"(band width in the lowest "
                        f"{BB_SQUEEZE_PERCENTILE:.0f}% of the last {BB_SQUEEZE_LOOKBACK} bars) "
                        f"{timestamp_str}"
                    ),
                    "index": pattern_index,
                    "confidence": confidence,
                    "details": {
                        "current_width": float(current_width),
                        "percentile_width": float(percentile_width),
                        "width_percentile": float(width_percentile),
                        "bars_in_state": int(bars),
                        "periods_ago": 0
                    }
                })

        if all(k in technical_history for k in ["bb_upper", "bb_lower", "kc_upper", "kc_lower"]):
            in_squeeze, bars_in_squeeze, bars_since_release = detect_keltner_squeeze_numba(
                technical_history["kc_upper"],
                technical_history["kc_lower"],
                technical_history["bb_upper"],
                technical_history["bb_lower"]
            )
            if in_squeeze:
                pattern_index = len(technical_history["bb_upper"]) - 1
                timestamp_str = self._format_pattern_time(0, pattern_index, timestamps)
                confidence = 85
                bar_label = self._bar_label(bars_in_squeeze)
                patterns.append({
                    "type": "ttm_squeeze",
                    "description": (
                        "TTM Squeeze detected "
                        f"(in compression for {bars_in_squeeze} {bar_label}) {timestamp_str}"
                    ),
                    "index": pattern_index,
                    "confidence": confidence,
                    "details": {
                        "squeeze_type": "ttm",
                        "bars_in_squeeze": int(bars_in_squeeze),
                        "periods_ago": 0
                    }
                })
            elif bars_since_release >= 0:
                pattern_index = len(technical_history["bb_upper"]) - 1 - bars_since_release
                timestamp_str = self._format_pattern_time(
                    bars_since_release, pattern_index, timestamps
                )
                patterns.append({
                    "type": "ttm_squeeze_fired",
                    "description": f"TTM Squeeze fired (compression ended) {timestamp_str}",
                    "index": pattern_index,
                    "confidence": 85,
                    "details": {
                        "squeeze_type": "ttm",
                        "bars_since_release": int(bars_since_release),
                        "periods_ago": int(bars_since_release)
                    }
                })

        return patterns

    def _detect_stochastic_patterns(
        self,
        stoch_k: np.ndarray,
        stoch_d: np.ndarray,
        timestamps: list | None
    ) -> list[dict[str, Any]]:

        patterns = []

        is_oversold, periods_ago, stoch_value = detect_stoch_oversold_numba(stoch_k)
        if is_oversold:
            pattern_index = len(stoch_k) - 1
            bars = periods_ago + 1
            confidence = min(100, int(50 + (20 - stoch_value) * 2.5))
            patterns.append({
                "type": "stoch_oversold",
                "description": f"Stochastic oversold for {bars} {self._bar_label(bars)} (current %K: {stoch_value:.2f}) now",
                "index": pattern_index,
                "confidence": confidence,
                "details": {
                    "stoch_k_value": float(stoch_value),
                    "threshold": 20.0,
                    "periods_ago": int(periods_ago)
                }
            })

        is_overbought, periods_ago, stoch_value = detect_stoch_overbought_numba(stoch_k)
        if is_overbought:
            pattern_index = len(stoch_k) - 1
            bars = periods_ago + 1
            confidence = min(100, int(50 + (stoch_value - 80) * 2.5))
            patterns.append({
                "type": "stoch_overbought",
                "description": f"Stochastic overbought for {bars} {self._bar_label(bars)} (current %K: {stoch_value:.2f}) now",
                "index": pattern_index,
                "confidence": confidence,
                "details": {
                    "stoch_k_value": float(stoch_value),
                    "threshold": 80.0,
                    "periods_ago": int(periods_ago)
                }
            })

        found, periods_ago, k_val, d_val, in_oversold = detect_stoch_bullish_crossover_numba(stoch_k, stoch_d)
        if found:
            pattern_index = len(stoch_k) - 1 - periods_ago
            timestamp_str = self._format_pattern_time(periods_ago, pattern_index, timestamps)
            desc = f"Stochastic bullish crossover {timestamp_str}"
            if in_oversold:
                desc += " (oversold before the cross)"
            confidence = 80 if in_oversold else 60
            patterns.append({
                "type": "stoch_bullish_crossover",
                "description": desc,
                "index": pattern_index,
                "confidence": confidence,
                "details": {
                    "stoch_k": float(k_val),
                    "stoch_d": float(d_val),
                    "in_oversold": in_oversold,
                    "periods_ago": int(periods_ago)
                }
            })

        found, periods_ago, k_val, d_val, in_overbought = detect_stoch_bearish_crossover_numba(stoch_k, stoch_d)
        if found:
            pattern_index = len(stoch_k) - 1 - periods_ago
            timestamp_str = self._format_pattern_time(periods_ago, pattern_index, timestamps)
            desc = f"Stochastic bearish crossover {timestamp_str}"
            if in_overbought:
                desc += " (overbought before the cross)"
            confidence = 80 if in_overbought else 60
            patterns.append({
                "type": "stoch_bearish_crossover",
                "description": desc,
                "index": pattern_index,
                "confidence": confidence,
                "details": {
                    "stoch_k": float(k_val),
                    "stoch_d": float(d_val),
                    "in_overbought": in_overbought,
                    "periods_ago": int(periods_ago)
                }
            })

        return patterns

    def _detect_ma_crossover_patterns(
        self,
        sma_values: dict[int, float],
        technical_history: dict[str, np.ndarray],
        timestamps: list | None
    ) -> list[dict[str, Any]]:

        patterns = []

        sma_20_array = technical_history.get("sma_20")
        sma_50_array = technical_history.get("sma_50")
        sma_200_array = technical_history.get("sma_200")

        if (sma_values is None or len(sma_values) == 0) and (sma_50_array is not None or sma_200_array is not None):
            sma_values = {}
            if sma_20_array is not None and len(sma_20_array) > 0:
                sma_values[20] = float(sma_20_array[-1])
            if sma_50_array is not None and len(sma_50_array) > 0:
                sma_values[50] = float(sma_50_array[-1])
            if sma_200_array is not None and len(sma_200_array) > 0:
                sma_values[200] = float(sma_200_array[-1])

        if sma_50_array is not None and sma_200_array is not None:
            found, periods_ago, sma_50_val, sma_200_val = detect_golden_cross_numba(sma_50_array, sma_200_array)
            if found:
                pattern_index = len(sma_50_array) - 1 - periods_ago
                timestamp_str = self._format_pattern_time(periods_ago, pattern_index, timestamps)

                pct_separation = abs((sma_50_val - sma_200_val) / sma_200_val) * 100 if sma_200_val != 0 else 0
                confidence = min(100, int(50 + pct_separation * 10))

                patterns.append({
                    "type": "golden_cross",
                    "description": f"Golden Cross: 50 SMA crossed above 200 SMA {timestamp_str} (bullish long-term signal)",
                    "index": pattern_index,
                    "confidence": confidence,
                    "details": {
                        "sma_50": float(sma_50_val),
                        "sma_200": float(sma_200_val),
                        "periods_ago": int(periods_ago)
                    }
                })

            found, periods_ago, sma_50_val, sma_200_val = detect_death_cross_numba(sma_50_array, sma_200_array)
            if found:
                pattern_index = len(sma_50_array) - 1 - periods_ago
                timestamp_str = self._format_pattern_time(periods_ago, pattern_index, timestamps)

                pct_separation = abs((sma_200_val - sma_50_val) / sma_200_val) * 100 if sma_200_val != 0 else 0
                confidence = min(100, int(50 + pct_separation * 10))

                patterns.append({
                    "type": "death_cross",
                    "description": f"Death Cross: 50 SMA crossed below 200 SMA {timestamp_str} (bearish long-term signal)",
                    "index": pattern_index,
                    "confidence": confidence,
                    "details": {
                        "sma_50": float(sma_50_val),
                        "sma_200": float(sma_200_val),
                        "periods_ago": int(periods_ago)
                    }
                })

        if sma_20_array is not None and sma_50_array is not None:
            found, is_bullish, periods_ago, sma_20_val, sma_50_val = (
                detect_short_term_crossover_numba(sma_20_array, sma_50_array)
            )
            if found:
                cross_type = "bull" if is_bullish else "bear"
                pattern_index = len(sma_20_array) - 1 - periods_ago
                timestamp_str = self._format_pattern_time(periods_ago, pattern_index, timestamps)
                patterns.append({
                    "type": f"ma_short_term_{cross_type}_crossover",
                    "description": f'20 SMA crossed {"above" if is_bullish else "below"} 50 SMA {timestamp_str} ({cross_type} short-term signal)',
                    "index": pattern_index,
                    "details": {
                        "is_bullish": is_bullish,
                        "sma_20": float(sma_20_val),
                        "sma_50": float(sma_50_val),
                        "periods_ago": int(periods_ago)
                    }
                })

        if sma_values is not None and 20 in sma_values and 50 in sma_values and 200 in sma_values:
            sma_20 = sma_values[20]
            sma_50 = sma_values[50]
            sma_200 = sma_values[200]

            if sma_20 > sma_50 > sma_200:
                patterns.append({
                    "type": "ma_bullish_alignment",
                    "description": "Bullish MA alignment (20>50>200 SMA) - current configuration",
                    "index": 0,
                    "details": {
                        "sma_20": float(sma_20),
                        "sma_50": float(sma_50),
                        "sma_200": float(sma_200),
                        "periods_ago": 0
                    }
                })

            elif sma_20 < sma_50 < sma_200:
                patterns.append({
                    "type": "ma_bearish_alignment",
                    "description": "Bearish MA alignment (20<50<200 SMA) - current configuration",
                    "index": 0,
                    "details": {
                        "sma_20": float(sma_20),
                        "sma_50": float(sma_50),
                        "sma_200": float(sma_200),
                        "periods_ago": 0
                    }
                })

        if sma_values is not None and 50 in sma_values and 200 in sma_values:
            sma_50 = sma_values[50]
            sma_200 = sma_values[200]

            pct_distance = abs((sma_50 / sma_200 - 1.0) * 100)

            if pct_distance < 2.0:
                if sma_50 > sma_200:
                    patterns.append({
                        "type": "golden_cross_active",
                        "description": "Golden Cross active: 50 SMA above 200 SMA (bullish) - current configuration",
                        "index": 0,
                        "details": {
                            "sma_50": float(sma_50),
                            "sma_200": float(sma_200),
                            "pct_distance": float(pct_distance),
                            "periods_ago": 0
                        }
                    })
                else:
                    patterns.append({
                        "type": "death_cross_active",
                        "description": "Death Cross active: 50 SMA below 200 SMA (bearish) - current configuration",
                        "index": 0,
                        "details": {
                            "sma_50": float(sma_50),
                            "sma_200": float(sma_200),
                            "pct_distance": float(pct_distance),
                            "periods_ago": 0
                        }
                    })

        return patterns

    def _detect_volume_patterns(
        self,
        volume: np.ndarray,
        prices: np.ndarray,
        timestamps: list | None
    ) -> list[dict[str, Any]]:

        patterns = []

        is_spike, current_vol, avg_vol, spike_ratio = detect_volume_spike_numba(volume)
        if is_spike:
            pattern_index = len(volume) - 1
            timestamp_str = self._format_pattern_time(0, pattern_index, timestamps)
            confidence = min(100, int(50 + (spike_ratio - 1.5) * 25))
            patterns.append({
                "type": "volume_spike",
                "description": f"Volume spike: {spike_ratio:.2f}x average ({current_vol:.0f} vs {avg_vol:.0f}) {timestamp_str}",
                "index": pattern_index,
                "confidence": confidence,
                "details": {
                    "current_volume": float(current_vol),
                    "average_volume": float(avg_vol),
                    "spike_ratio": float(spike_ratio),
                    "periods_ago": 0
                }
            })

        is_dryup, current_vol, avg_vol, dryup_ratio = detect_volume_dryup_numba(volume)
        if is_dryup:
            pattern_index = len(volume) - 1
            timestamp_str = self._format_pattern_time(0, pattern_index, timestamps)
            confidence = min(100, int(50 + (0.5 - dryup_ratio) * 100))
            patterns.append({
                "type": "volume_dryup",
                "description": f"Volume dry-up: {dryup_ratio:.2f}x average (potential breakout setup) {timestamp_str}",
                "index": pattern_index,
                "confidence": confidence,
                "details": {
                    "current_volume": float(current_vol),
                    "average_volume": float(avg_vol),
                    "dryup_ratio": float(dryup_ratio),
                    "periods_ago": 0
                }
            })

        is_climax, current_vol, avg_vol, climax_ratio = detect_climax_volume_numba(volume)
        if is_climax:
            pattern_index = len(volume) - 1
            timestamp_str = self._format_pattern_time(0, pattern_index, timestamps)
            confidence = min(100, int(40 + climax_ratio * 12))
            patterns.append({
                "type": "climax_volume",
                "description": f"Climax volume: {climax_ratio:.2f}x average (potential exhaustion) {timestamp_str}",
                "index": pattern_index,
                "confidence": confidence,
                "details": {
                    "current_volume": float(current_vol),
                    "average_volume": float(avg_vol),
                    "climax_ratio": float(climax_ratio),
                    "periods_ago": 0
                }
            })

        found, is_bearish, price_chg, vol_chg = detect_volume_price_divergence_numba(volume, prices)
        if found:
            div_type = "bearish" if is_bearish else "bullish"
            pattern_index = len(volume) - 1
            timestamp_str = self._format_pattern_time(0, pattern_index, timestamps)
            desc = f"{div_type.capitalize()} volume-price divergence"
            if is_bearish:
                desc += f" (price rising, volume falling - weak rally) {timestamp_str}"
            else:
                desc += f" (price falling, volume falling - weak selloff) {timestamp_str}"

            vol_divergence = abs(vol_chg)
            confidence = min(100, int(50 + vol_divergence * 2))
            patterns.append({
                "type": f"volume_price_divergence_{div_type}",
                "description": desc,
                "index": pattern_index,
                "confidence": confidence,
                "details": {
                    "is_bearish": is_bearish,
                    "price_change_pct": float(price_chg),
                    "volume_change_pct": float(vol_chg),
                    "periods_ago": 0
                }
            })

        found, is_accumulation, strength, up_vol_ratio = detect_accumulation_distribution_numba(volume, prices)
        if found:
            phase = "Accumulation" if is_accumulation else "Distribution"
            bars = accumulation_distribution_streak_numba(volume, prices, is_accumulation)
            pattern_index = len(volume) - 1
            timestamp_str = self._format_pattern_time(0, pattern_index, timestamps)
            desc = (
                f"{phase} for {bars} {self._bar_label(bars)} (strength: {strength:.2f}) "
                f"over last 10 periods {timestamp_str}"
            )

            confidence = min(100, int(50 + strength * 50))
            patterns.append({
                "type": f"volume_{phase.lower()}",
                "description": desc,
                "index": pattern_index,
                "confidence": confidence,
                "details": {
                    "is_accumulation": is_accumulation,
                    "strength": float(strength),
                    "up_volume_ratio": float(up_vol_ratio),
                    "lookback_periods": 10,
                    "bars_in_state": int(bars),
                    "periods_ago": 0
                }
            })

        return patterns
