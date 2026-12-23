
import math
import re
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

import numpy as np

from src.logger.logger import Logger
from src.utils.data_utils import (
    get_indicator_value,
    get_last_n_valid,
    get_last_valid_value,
)
from src.utils.pattern_recency import is_pattern_recent
from src.utils.time_utils import utc_stamp

from ..pattern_engine.indicator_patterns.volume_patterns import (
    calculate_average_volume_numba,
)

if TYPE_CHECKING:
    from src.utils.format_utils import FormatUtils


class TechnicalFormatter:
    EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
    MIN_TIMESTAMP_MS = (datetime.min.replace(tzinfo=UTC) - EPOCH).days * 86_400_000
    END_TIMESTAMP_MS = ((datetime.max.replace(tzinfo=UTC) - EPOCH).days + 1) * 86_400_000
    VOLUME_BASELINE_BARS = 20
    CLOSE_TREND_BARS = 24
    CHANGE_WINDOW = 12
    INDICATORS = (
        ("rsi", "RSI(14)", 2, "oversold <30, overbought >70", (30.0, 70.0), ('oversold', 'neutral', 'overbought')),
        ("stoch_k", "Stochastic %K(14,3,3)", 2, "oversold <20, overbought >80", (20.0, 80.0), ('oversold', 'neutral', 'overbought')),
        ("stoch_d", "Stochastic %D(14,3,3)", 2, "", None, None),
        ("williams_r", "Williams %R(14)", 2, "oversold <-80, overbought >-20", (-80.0, -20.0), ('oversold', 'neutral', 'overbought')),
        ("mfi", "MFI(14)", 2, "oversold <20, overbought >80", (20.0, 80.0), ('oversold', 'neutral', 'overbought')),
        ("cci", "CCI(14)", 2, "oversold <-100, overbought >100", (-100.0, 100.0), ('oversold', 'neutral', 'overbought')),
        ("macd_line", "MACD line(12,26,9)", 2, "", None, None),
        ("macd_signal", "MACD signal(12,26,9)", 2, "", None, None),
        ("macd_hist", "MACD histogram(12,26,9)", 2, "", None, None),
        ("tsi", "TSI(20,10)", 2, "", None, None),
        ("rmi", "RMI(20,5)", 2, "", None, None),
        ("ppo", "PPO(12,26)", 4, "", None, None),
        ("roc_14", "ROC(14) %", 2, "", None, None),
        ("uo", "Ultimate Oscillator", 2, "", None, None),
        ("trix", "TRIX(20)", 4, "", None, None),
        ("pfe", "PFE(20,5)", 2, "", None, None),
        ("vortex_plus", "Vortex VI+(20)", 2, "", None, None),
        ("vortex_minus", "Vortex VI-(20)", 2, "", None, None),
        ("kst", "KST", 2, "", None, None),
        ("coppock", "Coppock", 2, "", None, None),
        ("atr", "ATR(20)", 2, "", None, None),
        ("atr_percent", "ATR% of close", 2, "", None, None),
        ("bb_percent_b", "Bollinger %B(20,2)", 2, "below lower band <0, above upper band >1", (0.0, 1.0), ('below lower band', 'inside bands', 'above upper band')),
        ("cmf", "Chaikin Money Flow(20)", 4, "distribution <-0.1, accumulation >0.1", (-0.1, 0.1), ('distribution', 'neutral', 'accumulation')),
        ("force_index", "Force Index(20)", 0, "", None, None),
        ("net_flow_ratio", "Net Flow Ratio(10)", 4, "", None, None),
        ("zscore", "Z-score(20)", 2, "stretched below -2, stretched above 2", (-2.0, 2.0), ('stretched low', 'normal', 'stretched high')),
        ("hurst", "Hurst(20)", 2, "mean-reverting <0.5, trending >0.5", (0.5, 0.5), ('mean-reverting', 'random walk', 'trending')),
        ("kurtosis", "Kurtosis(20)", 2, "", None, None),
        ("skewness", "Skewness(20)", 2, "", None, None),
        ("entropy", "Entropy(20)", 3, "", None, None),
        ("variance", "Variance(20) in price^2", 2, "", None, None),
        ("linreg_slope", "LinReg slope(14)", 2, "", None, None),
        ("linreg_r2", "LinReg R²(14)", 3, "", None, None),
    )
    DELTA_ONLY = (("obv", "OBV"), ("pvt", "PVT"), ("ad_line", "AD Line"))

    def __init__(self, technical_calculator, logger: Logger | None = None, format_utils: "FormatUtils | None" = None):

        self.technical_calculator = technical_calculator
        self.logger = logger
        if format_utils is None:
            raise ValueError("format_utils is required for TechnicalFormatter")
        self.format_utils = format_utils

    def format_technical_analysis(
        self, context, timeframe: str, previous_indicators: dict[str, Any] | None = None
    ) -> str:

        if not context.technical_data:
            return "### Indicators\nNo technical data available."
        td = context.technical_data
        history = context.technical_history or {}
        blocks = [
            self.format_last_candle(context.ohlcv_candles, timeframe),
            self.format_regime_inputs(td, history, context.ohlcv_candles, timeframe),
            self.format_indicators(td, history, previous_indicators or {}, timeframe),
        ]
        return "\n\n".join(block for block in blocks if block)

    def format_detected_patterns(self, context, timeframe: str) -> str:

        return self._format_patterns_section(context, timeframe).strip()

    @classmethod
    def _finite_rows(cls, ohlcv: Any) -> np.ndarray | None:

        if ohlcv is None or len(ohlcv) == 0:
            return None
        rows = np.asarray(ohlcv, dtype=float)
        timestamps = rows[:, 0]
        valid = np.isfinite(rows[:, :6]).all(axis=1)
        valid &= (timestamps >= cls.MIN_TIMESTAMP_MS) & (timestamps < cls.END_TIMESTAMP_MS)
        rows = rows[valid]
        return rows if len(rows) else None

    def format_last_candle(self, ohlcv: Any, timeframe: str) -> str:

        rows = self._finite_rows(ohlcv)
        if rows is None:
            return ""
        facts = self._candle_facts_from_rows(rows)
        fmt = self.format_utils.fmt
        price = self.format_utils.fmt_price
        parts = [
            f"time {facts['time']}",
            f"open {price(facts['open'], grouping=False)}",
            f"high {price(facts['high'], grouping=False)}",
            f"low {price(facts['low'], grouping=False)}",
            f"close {price(facts['close'], grouping=False)}",
            f"volume {fmt(facts['volume'], 2)}",
            self._volume_ratio(facts, timeframe),
        ]
        window = rows[-self.CLOSE_TREND_BARS:]
        if len(window) >= 2 and window[0, 4] != 0:
            change = (window[-1, 4] / window[0, 4] - 1) * 100
            green = int(np.count_nonzero(window[:, 4] >= window[:, 1]))
            parts.append(
                f"close change over last {len(window)} closed {timeframe} candles {change:+.2f}% "
                f"({green} green / {len(window) - green} red)"
            )
        return f"### Last Closed Candle ({timeframe})\n" + " | ".join(parts)

    @classmethod
    def closed_candle_facts(cls, ohlcv: Any) -> dict[str, Any] | None:

        rows = cls._finite_rows(ohlcv)
        if rows is None:
            return None
        return cls._candle_facts_from_rows(rows)

    @classmethod
    def _candle_facts_from_rows(cls, rows: np.ndarray) -> dict[str, Any]:

        last = rows[-1]
        volume = float(last[5])
        is_valid, average, samples = calculate_average_volume_numba(
            rows[:, 5], cls.VOLUME_BASELINE_BARS
        )
        mean = float(average) if is_valid and average > 0 else None
        stamp = cls.EPOCH + timedelta(milliseconds=math.floor(last[0]))
        return {
            "time": utc_stamp(stamp, include_seconds=False),
            "open": float(last[1]),
            "high": float(last[2]),
            "low": float(last[3]),
            "close": float(last[4]),
            "volume": volume,
            "volume_mean": mean,
            "volume_samples": int(samples) if is_valid else 0,
            "volume_ratio_x": volume / mean if mean is not None else None,
        }

    def _volume_ratio(self, facts: dict[str, Any], timeframe: str) -> str:

        mean = facts["volume_mean"]
        ratio = facts["volume_ratio_x"]
        if mean is None or ratio is None:
            return f"volume ratio unavailable (no {self.VOLUME_BASELINE_BARS}-candle baseline)"
        return (
            f"volume vs mean of previous {facts['volume_samples']} closed {timeframe} candles "
            f"({self.format_utils.fmt(mean, 2)}) = {ratio:.2f}x"
        )

    def format_regime_inputs(self, td: dict, history: dict, ohlcv: Any, timeframe: str) -> str:

        adx = self._value(td, "adx")
        plus_di = self._value(td, "plus_di")
        minus_di = self._value(td, "minus_di")
        chop = self._value(td, "choppiness")
        parts = []
        if adx is not None:
            change = self._window_change(history, "adx")
            change_text = f" (change over last {self.CHANGE_WINDOW} closed candles {change:+.2f})" if change is not None else ""
            parts.append(f"ADX(14) {timeframe} {adx:.2f}{change_text}")
        if plus_di is not None and minus_di is not None:
            gap = plus_di - minus_di
            leader = "+DI" if gap > 0 else "-DI" if gap < 0 else "neither"
            parts.append(f"+DI {plus_di:.2f} | -DI {minus_di:.2f} | leading DI: {leader} by {abs(gap):.2f} points")
        if chop is not None:
            parts.append(
                f"Choppiness(14) {chop:.2f} (ranging >61.8; 38.2-61.8 transitional band; below 38.2 requires ADX confirmation in Decision Protocol)"
            )
        rows = self._finite_rows(ohlcv)
        close = float(rows[-1, 4]) if rows is not None else None
        sma_parts = []
        for period in (20, 50, 200):
            sma = self._value(td, f"sma_{period}")
            if sma is not None and sma > 0 and close is not None:
                sma_parts.append(f"last close vs SMA{period} {timeframe} {(close - sma) / sma * 100:+.2f}%")
        parts.extend(sma_parts)
        sma50, sma200 = self._value(td, "sma_50"), self._value(td, "sma_200")
        if sma50 and sma200 and sma50 > 0 and sma200 > 0:
            relation = ">" if sma50 > sma200 else "<"
            parts.append(f"SMA50 {timeframe} {relation} SMA200 {timeframe} ({(sma50 - sma200) / sma200 * 100:+.2f}%)")
        direction = self._value(td, "supertrend_direction")
        if direction is not None:
            parts.append(f"Supertrend(20,3) {timeframe} {self.format_utils.get_supertrend_direction_string(direction).lower()}")
        cloud = self._cloud_position(td, close)
        if cloud:
            parts.append(f"last close vs Ichimoku cloud {timeframe}: {cloud}")
        td_setup = self._td_setup(td)
        if td_setup:
            parts.append(td_setup)
        if not parts:
            return ""
        return f"### Regime Inputs ({timeframe})\n" + "\n".join(f"- {part}" for part in parts)

    def format_indicators(
        self, td: dict, history: dict, previous: dict[str, Any], timeframe: str
    ) -> str:

        rows = []
        for key, label, precision, thresholds, bounds, names in self.INDICATORS:
            now = self._value(td, key)
            if now is None:
                continue
            prev = self._resolve(previous.get(key))
            change = self._window_change(history, key)
            zone = self._zone(now, bounds, names)
            rows.append(" | ".join((
                label,
                self._number(now, precision),
                self._number(prev, precision) if prev is not None else "n/a",
                self._signed(change, precision) if change is not None else "n/a",
                f"{zone} ({thresholds})" if zone else "",
            )))
        for key, label in self.DELTA_ONLY:
            series = history.get(key)
            if isinstance(series, np.ndarray) and len(series) >= 2 and np.isfinite(series[-2:]).all():
                rows.append(f"{label} (absolute level has an arbitrary origin) | n/a | n/a | n/a | change on last closed candle {series[-1] - series[-2]:+.2f}")
        if not rows:
            return ""
        return (
            f"### Indicators ({timeframe}, closed candles)\n"
            "indicator | now | previous cycle | change over last 12 closed candles | zone (thresholds)\n"
            + "\n".join(rows)
        )

    @staticmethod
    def _zone(value: float, bounds: tuple[float, float] | None, names: tuple[str, str, str] | None) -> str:

        if bounds is None or names is None:
            return ""
        if value < bounds[0]:
            return names[0]
        if value > bounds[1]:
            return names[2]
        return names[1]

    @staticmethod
    def _number(value: float, precision: int) -> str:

        return f"{value:.{precision}f}"

    @staticmethod
    def _signed(value: float, precision: int) -> str:

        return f"{value:+.{precision}f}"

    @staticmethod
    def _resolve(raw: Any) -> float | None:

        if isinstance(raw, (list, tuple, np.ndarray)):
            raw = raw[-1] if len(raw) else None
        if raw is None or isinstance(raw, bool):
            return None
        try:
            value = float(raw)
        except (TypeError, ValueError):
            return None
        return value if math.isfinite(value) else None

    def _value(self, td: dict, key: str) -> float | None:

        return self._resolve(get_indicator_value(td, key)) if key in td else None

    def _window_change(self, history: dict, key: str) -> float | None:

        series = history.get(key)
        if not isinstance(series, np.ndarray) or series.ndim != 1:
            return None
        window = get_last_n_valid(series, self.CHANGE_WINDOW)
        if len(window) < 2:
            return None
        return float(window[-1] - window[0])

    def _cloud_position(self, td: dict, close: float | None) -> str:

        span_a = get_last_valid_value(td.get("ichimoku_span_a"))
        span_b = get_last_valid_value(td.get("ichimoku_span_b"))
        if span_a is None or span_b is None or close is None:
            return ""
        if close > max(span_a, span_b):
            return "above"
        if close < min(span_a, span_b):
            return "below"
        return "inside"

    @staticmethod
    def _td_setup(td: dict) -> str:

        value = get_last_valid_value(td.get("td_setup"))
        if value is None or int(abs(value)) < 1:
            return ""
        count = int(abs(value))
        side = "up" if value > 0 else "down"
        exhausted = " (8 or more = exhausted)" if count >= 8 else ""
        return f"TD Setup count {count} {side}{exhausted}"

    def _format_patterns_section(self, context, timeframe: str) -> str:

        if context.technical_patterns:
            pattern_summaries = []
            last_candle_index = len(context.ohlcv_candles) - 1 if context.ohlcv_candles is not None else None
            dedup_tracker: dict[tuple[str, str], dict] = {}
            for category, patterns_list in context.technical_patterns.items():
                if patterns_list:
                    for pattern_dict in patterns_list:
                        pattern_index = pattern_dict.get("index", None)
                        total_candles = last_candle_index + 1 if last_candle_index is not None else None
                        is_recent = is_pattern_recent(pattern_index, total_candles, category, timeframe)

                        if is_recent:
                            pattern_type = pattern_dict.get("type", "")
                            base_type = self._get_dedup_key(category, pattern_type)
                            dedup_key = (category, base_type)
                            periods_ago_val = pattern_dict.get("details", {}).get("periods_ago", 999)
                            if dedup_key not in dedup_tracker or periods_ago_val < dedup_tracker[dedup_key]["periods"]:
                                dedup_tracker[dedup_key] = {
                                    "pattern": pattern_dict,
                                    "periods": periods_ago_val,
                                    "category": category
                                }
            for dedup_key, entry in dedup_tracker.items():
                pattern_dict = entry["pattern"]
                category = entry["category"]
                description = pattern_dict.get("description", f"Unknown {category} pattern")
                compressed_desc = self._compress_pattern_description(description)
                pattern_summaries.append(f"- {compressed_desc}")
            if pattern_summaries:
                if self.logger:
                    self.logger.debug("Including %s recent patterns in technical analysis (dedup + recency filter)", len(pattern_summaries))
                return "\n\n### Detected Patterns:\n" + "\n".join(pattern_summaries[-25:])


        return ""

    def _compress_pattern_description(self, description: str) -> str:



        description = re.sub(r" at \d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}(?: UTC)?", "", description)

        description = re.sub(r" \(index \d+\)", "", description)

        replacements = {
            "crossover": "×",
            "bullish": "bull",
            "bearish": "bear",
            "histogram": "hist",
            "periods ago": "bars ago",
            "period ago": "bar ago",
            "detected": "",
            "squeeze": "sqz",
            "breakout imminent": "breakout",
            "zero-line cross": "zero×",
        }

        for old, new in replacements.items():
            description = description.replace(old, new)

        description = re.sub(r"\s+", " ", description).strip()

        return description
    def _get_dedup_key(self, category: str, pattern_type: str) -> str:

        base = pattern_type.replace("bullish_", "").replace("bearish_", "")
        if "oversold" in base or "overbought" in base:
            return f"{category}_level"
        if "divergence" in base:
            return base.split("_")[0] + "_divergence"
        return base
