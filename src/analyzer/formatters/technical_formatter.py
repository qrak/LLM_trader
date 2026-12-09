
import math
import re
from typing import TYPE_CHECKING, Any

import numpy as np

from src.logger.logger import Logger
from src.utils.data_utils import (
    get_indicator_value,
    get_last_n_valid,
    get_last_valid_value,
)
from src.utils.pattern_recency import is_pattern_recent

from ..pattern_engine.indicator_patterns.volume_patterns import (
    calculate_average_volume_numba,
)
from ..technical_calculator import TechnicalCalculator

if TYPE_CHECKING:
    from src.utils.format_utils import FormatUtils

_PRICE_ACTION_LOOKBACK = 24


class TechnicalFormatter:
    VOLUME_BASELINE_BARS = 20

    def __init__(self, technical_calculator, logger: Logger | None = None, format_utils: "FormatUtils | None" = None):

        self.technical_calculator = technical_calculator
        self.logger = logger
        if format_utils is None:
            raise ValueError("format_utils is required for TechnicalFormatter")
        self.format_utils = format_utils

    def format_technical_analysis(self, context, timeframe: str) -> str:

        if not context.technical_data:
            return "TECHNICAL ANALYSIS:\nNo technical data available."

        td = context.technical_data
        history = context.technical_history

        patterns_section = self._format_patterns_section(context, timeframe)
        price_action_section = self.format_price_action_section(context, td)
        momentum_section = self.format_momentum_section(td, history)
        trend_section = self.format_trend_section(td, history, float(context.ohlcv_candles[-1, 4]), timeframe)
        volume_section = self.format_volume_section(td, history, context.ohlcv_candles, timeframe)
        volatility_section = self.format_volatility_section(td, history)
        advanced_section = self.format_advanced_indicators_section(td, history)
        key_levels_section = self.format_key_levels_section(td, context.current_price)

        technical_analysis = f"""\n## Technical ({timeframe})\n\n{price_action_section}\n\n{momentum_section}\n\n{trend_section}\n\n{volatility_section}\n\n{volume_section}\n\n### Stats:\n- Hurst:{self.format_utils.fmt_ta(td, 'hurst', 2)} Z:{self.format_utils.fmt_ta(td, 'zscore', 2)} Kurt:{self.format_utils.fmt_ta(td, 'kurtosis', 2)}\n- Entropy:{self.format_utils.fmt_ta(td, 'entropy', 3)} Skew:{self.format_utils.fmt_ta(td, 'skewness', 2)} Var:{self.format_utils.fmt_ta(td, 'variance', 8)}\n- LinReg: Slope:{self.format_utils.fmt_ta(td, 'linreg_slope', 8)} R²:{self.format_utils.fmt_ta(td, 'linreg_r2', 3)}\n\n{key_levels_section}\n\n{advanced_section}\n\n{patterns_section}"""

        return technical_analysis

    @staticmethod
    def _finite_ohlcv_window(ohlcv_data: Any) -> Any:

        if ohlcv_data is None or len(ohlcv_data) < 2:
            return None
        window = (
            ohlcv_data[-_PRICE_ACTION_LOOKBACK:]
            if len(ohlcv_data) >= _PRICE_ACTION_LOOKBACK
            else ohlcv_data
        )
        finite_rows = window[np.isfinite(window[:, 1:6]).all(axis=1)]
        return finite_rows if len(finite_rows) >= 2 else None

    def format_price_action_section(self, context, td: dict) -> str:

        vwap_token = self._format_vwap_token(td, context.current_price)

        ohlcv_slice = self._finite_ohlcv_window(context.ohlcv_candles)
        if ohlcv_slice is None:
            return f"### Price Action:\n- Price:{self.format_utils.fmt(context.current_price)} | VWAP:{vwap_token} TWAP:{self.format_utils.fmt_ta(td, 'twap', 8)} ({TechnicalCalculator.PRICE_AVERAGE_WINDOW} bars)"

        opens = ohlcv_slice[:, 1]
        highs = ohlcv_slice[:, 2]
        lows = ohlcv_slice[:, 3]
        closes = ohlcv_slice[:, 4]
        volumes = ohlcv_slice[:, 5]

        close_delta = float(closes[-1] - closes[0])
        close_delta_pct = (close_delta / closes[0] * 100) if closes[0] != 0 else 0

        green_candles = int(np.count_nonzero(closes >= opens))
        red_candles = len(closes) - green_candles

        if abs(close_delta_pct) < 1.0:
            close_trend = f"→FLAT ({green_candles}G/{red_candles}R, {close_delta_pct:+.1f}%)"
        elif close_delta_pct > 0:
            close_trend = f"↑RISING ({green_candles}G/{red_candles}R, {close_delta_pct:+.1f}%)"
        else:
            close_trend = f"↓FALLING ({green_candles}G/{red_candles}R, {close_delta_pct:+.1f}%)"

        volume_bars = min(self.VOLUME_BASELINE_BARS, len(volumes) - 1)
        volume_baseline = float(np.mean(volumes[-(volume_bars + 1):-1]))
        volume_delta = float(volumes[-1] - volume_baseline)
        volume_delta_pct = (volume_delta / volume_baseline * 100) if volume_baseline != 0 else 0

        if abs(volume_delta_pct) < 10.0:
            volume_trend = f"→AT {volume_bars}-bar average ({volume_delta_pct:+.0f}%)"
        elif volume_delta_pct > 0:
            volume_trend = f"↑ABOVE {volume_bars}-bar average ({volume_delta_pct:+.0f}%)"
        else:
            volume_trend = f"↓BELOW {volume_bars}-bar average ({volume_delta_pct:+.0f}%)"

        hl_ranges = highs - lows
        hl_range_current = float(hl_ranges[-1])
        hl_range_avg = float(np.mean(hl_ranges))
        range_expansion = ((hl_range_current - hl_range_avg) / hl_range_avg * 100) if hl_range_avg != 0 else 0

        if abs(range_expansion) < 15.0:
            volatility_text = "NORMAL"
        elif range_expansion > 0:
            volatility_text = f"EXPANDING (+{range_expansion:.0f}%)"
        else:
            volatility_text = f"CONTRACTING ({range_expansion:.0f}%)"

        price_action = (
            "### Price Action:\n"
            f"- Price:{self.format_utils.fmt(context.current_price)} | Close Trend ({len(closes)} bars): {close_trend}\n"
            f"- Range: {self.format_utils.fmt(hl_range_current)} ({volatility_text}) | H:{self.format_utils.fmt(float(highs[-1]))} L:{self.format_utils.fmt(float(lows[-1]))}\n"
            f"- Volume (last closed candle): {volume_trend} | VWAP:{vwap_token} TWAP:{self.format_utils.fmt_ta(td, 'twap', 8)} ({TechnicalCalculator.PRICE_AVERAGE_WINDOW} bars)"
        )

        return price_action

    def format_momentum_section(self, td: dict, history: dict) -> str:

        rsi_temporal = self._format_temporal_array(history, "rsi", 12, 1)
        macd_hist_temporal = self._format_temporal_array(history, "macd_hist", 12, 2)
        stoch_k_temporal = self._format_temporal_array(history, "stoch_k", 12, 1)

        return f"""### Momentum:
- RSI:{self.format_utils.fmt_ta(td, 'rsi', 1)}{rsi_temporal} | MACD:{self.format_utils.fmt_ta(td, 'macd_line', 8)}/{self.format_utils.fmt_ta(td, 'macd_signal', 8)} Hist:{self.format_utils.fmt_ta(td, 'macd_hist', 8)}{macd_hist_temporal}
- Stoch %K:{self.format_utils.fmt_ta(td, 'stoch_k', 1)}{stoch_k_temporal} %D:{self.format_utils.fmt_ta(td, 'stoch_d', 1)} | Williams %R:{self.format_utils.fmt_ta(td, 'williams_r', 1)}
- TSI:{self.format_utils.fmt_ta(td, 'tsi', 2)} | RMI:{self.format_utils.fmt_ta(td, 'rmi', 1)} | PPO:{self.format_utils.fmt_ta(td, 'ppo', 2)} | ROC:{self.format_utils.fmt_ta(td, 'roc_14', 2)}"""

    def format_trend_section(self, td: dict, history: dict, current_price: float, timeframe: str) -> str:

        supertrend_direction = self.format_utils.get_supertrend_direction_string(td.get("supertrend_direction", 0))

        td_seq_str = self._format_td_setup(td)

        sma_str = self._format_sma_structure(td, timeframe, current_price)

        ichimoku_str = self._format_ichimoku_signal(td, current_price)

        adx_temporal = self._format_temporal_array(history, "adx", 12, 1)

        return (
            "### Trend:\n"
            f"- ADX:{self.format_utils.fmt_ta(td, 'adx', 1)}{adx_temporal} +DI:{self.format_utils.fmt_ta(td, 'plus_di', 1)} -DI:{self.format_utils.fmt_ta(td, 'minus_di', 1)} | Supertrend:{supertrend_direction}{td_seq_str}\n"
            f"- TRIX:{self.format_utils.fmt_ta(td, 'trix', 4)} | PFE:{self.format_utils.fmt_ta(td, 'pfe', 2)}{ichimoku_str}\n"
            f"- Vortex VI+:{self.format_utils.fmt_ta(td, 'vortex_plus', 2)} VI-:{self.format_utils.fmt_ta(td, 'vortex_minus', 2)}\n"
            f"{sma_str}"
        )

    def format_volume_section(
        self,
        td: dict,
        history: dict,
        ohlcv_candles: Any = None,
        timeframe: str | None = None,
    ) -> str:

        cmf_interpretation = self.format_utils.format_cmf_interpretation(td)

        mfi_temporal = self._format_temporal_array(history, "mfi", 12, 1)

        closed_candle_ratio = self._format_closed_candle_volume(ohlcv_candles, timeframe)
        obv = history.get("obv")
        obv_line = ""
        if isinstance(obv, np.ndarray) and len(obv) >= 2 and np.isfinite(obv[-2:]).all():
            obv_line = f"- OBV change (last closed candle): {obv[-1] - obv[-2]:+.2f}\n"

        return (
            "### Volume:\n"
            f"- MFI:{self.format_utils.fmt_ta(td, 'mfi', 1)}{mfi_temporal}\n"
            f"{obv_line}"
            f"- Chaikin MF:{self.format_utils.fmt_ta(td, 'cmf', 4)}{cmf_interpretation} | Force Index:{self.format_utils.fmt_ta(td, 'force_index', 0)}\n"
            f"- PVT:{self.format_utils.fmt_ta(td, 'pvt', 0)} | AD Line:{self.format_utils.fmt_ta(td, 'ad_line', 0)}\n"
            f"{closed_candle_ratio}"
        )

    def _format_closed_candle_volume(self, ohlcv_candles: Any, timeframe: str | None) -> str:

        window = self.VOLUME_BASELINE_BARS
        if ohlcv_candles is None or len(ohlcv_candles) < 2:
            return "- Closed-candle volume ratio: N/A (no candles)"
        try:
            volumes = np.asarray(ohlcv_candles, dtype=float)[:, 5]
        except (TypeError, ValueError, IndexError):
            return "- Closed-candle volume ratio: N/A (no candles)"
        is_valid, average, samples = calculate_average_volume_numba(volumes, window)
        current = float(volumes[-1]) if math.isfinite(float(volumes[-1])) else None
        if current is None:
            return "- Closed-candle volume ratio: N/A (last volume is not finite)"
        if not is_valid or average <= 0:
            return (
                f"- Closed-candle volume: {self.format_utils.fmt(current, 2)} "
                f"(no {window}-candle baseline)"
            )
        return (
            f"- Closed-candle volume ratio: {self.format_utils.fmt(current, 2)} / "
            f"{self.format_utils.fmt(average, 2)} mean of the previous {samples} closed "
            f"{timeframe or 'analysis'} candles = {current / average:.2f}×"
        )

    def format_volatility_section(self, td: dict, history: dict) -> str:

        atr_temporal = self._format_temporal_array(history, "atr", 12, 2)

        bb_percent_b_temporal = self._format_temporal_array(history, "bb_percent_b", 12, 2)

        chop_str = self._format_choppiness(td)

        return (
            "### Volatility:\n"
            f"- BB: U:{self.format_utils.fmt_ta(td, 'bb_upper', 8)} M:{self.format_utils.fmt_ta(td, 'bb_middle', 8)} L:{self.format_utils.fmt_ta(td, 'bb_lower', 8)} %B:{self.format_utils.fmt_ta(td, 'bb_percent_b', 2)}{bb_percent_b_temporal}\n"
            f"- ATR:{self.format_utils.fmt_ta(td, 'atr', 8)}{atr_temporal} | KC: U:{self.format_utils.fmt_ta(td, 'kc_upper', 8)} M:{self.format_utils.fmt_ta(td, 'kc_middle', 8)} L:{self.format_utils.fmt_ta(td, 'kc_lower', 8)}\n"
            f"{chop_str}"
        )

    def format_key_levels_section(self, td: dict, current_price: float | None) -> str:

        if current_price is not None and (not math.isfinite(current_price) or current_price <= 0):
            current_price = None
        raw_atr = get_indicator_value(td, "atr")
        atr = raw_atr if isinstance(raw_atr, float) and math.isfinite(raw_atr) and raw_atr > 0 else None
        lines = ["### Levels:"]
        if current_price is not None:
            lines.append("Distances from live price: level minus live price, in quote units, % of live price, and ATR when available.")
        if current_price is not None and atr is not None:
            lines.append(
                f"- 1× ATR stop floor from live price: LONG SL at or below "
                f"{self.format_utils.fmt(current_price - atr, 8)}, SHORT SL at or above "
                f"{self.format_utils.fmt(current_price + atr, 8)} (ATR {self.format_utils.fmt(atr, 8)})"
            )
        for source, levels in (
            (
                f"Rolling candle low/high = Donchian ({TechnicalCalculator.LEVEL_WINDOW} bars)",
                (("Support", "basic_support"), ("Resistance", "basic_resistance")),
            ),
            (
                f"Retested S/R ({TechnicalCalculator.RETEST_WINDOW} bars)",
                (("Support", "retested_support"), ("Resistance", "retested_resistance")),
            ),
            ("Classic pivot (derived from the last closed candle's high, low and close, so they describe the next candle rather than the candle that produced them)", (
                ("P", "pivot_point"), ("S1", "pivot_s1"), ("S2", "pivot_s2"), ("S3", "pivot_s3"),
                ("R1", "pivot_r1"), ("R2", "pivot_r2"), ("R3", "pivot_r3"),
            )),
            ("Fibonacci pivot (derived from the last closed candle's high, low and close, so they describe the next candle rather than the candle that produced them)", (
                ("P", "fib_pivot_point"), ("S1", "fib_pivot_s1"), ("S2", "fib_pivot_s2"),
                ("R1", "fib_pivot_r1"), ("R2", "fib_pivot_r2"),
            )),
        ):
            rendered = ", ".join(
                f"{label}:{self._format_level(get_indicator_value(td, key), current_price, atr)}"
                for label, key in levels
            )
            lines.append(f"- {source}: {rendered}")
        lower = get_indicator_value(td, "donchian_lower")
        upper = get_indicator_value(td, "donchian_upper")
        if (
            current_price is not None and isinstance(lower, float) and isinstance(upper, float)
            and 0 < lower < upper < math.inf
        ):
            position = (current_price - lower) / (upper - lower) * 100
            lines.append(f"- Live price position in Donchian ({TechnicalCalculator.LEVEL_WINDOW} bars): {position:.1f}% (lower=0%, upper=100%; not clamped)")
        return "\n".join(lines)

    def _format_level(self, level: float | str, current_price: float | None, atr: float | None) -> str:

        if not isinstance(level, float) or not math.isfinite(level) or level <= 0:
            return "N/A"
        price = self.format_utils.fmt(level, 8)
        if current_price is None:
            return price
        delta = level - current_price
        sign = "+" if delta > 0 else "-" if delta < 0 else ""
        signed = f"{sign}{self._two_decimals(self.format_utils.fmt(abs(delta), 8))}" if delta else "0.00"
        atr_distance = ""
        if atr is not None:
            atr_ratio = delta / atr
            atr_distance = f"; {atr_ratio:+.2f} ATR" if abs(atr_ratio) >= 0.005 else "; 0.00 ATR"
        return f"{price} ({signed}; {delta / current_price * 100:+.2f}%{atr_distance})"

    @staticmethod
    def _two_decimals(text: str) -> str:

        whole, dot, fraction = text.partition(".")
        if not dot:
            return text
        return f"{whole}.{fraction.rstrip('0').ljust(2, '0')}"

    def format_advanced_indicators_section(self, td: dict, history: dict) -> str:

        cci_temporal = self._format_temporal_array(history, "cci", 12, 1)

        coppock_temporal = self._format_temporal_array(history, "coppock", 12, 2)

        kst_temporal = self._format_temporal_array(history, "kst", 12, 2)

        return (
            "### Advanced:\n"
            f"- CCI:{self.format_utils.fmt_ta(td, 'cci', 1)}{cci_temporal} | ATR%:{self.format_utils.fmt_ta(td, 'atr_percent', 2)}% | SAR:{self.format_utils.fmt_ta(td, 'sar', 8)}\n"
            f"- UltOsc:{self.format_utils.fmt_ta(td, 'uo', 1)} | Coppock:{self.format_utils.fmt_ta(td, 'coppock', 2)}{coppock_temporal} | KST:{self.format_utils.fmt_ta(td, 'kst', 2)}{kst_temporal}\n"
            f"- Chandelier: Long:{self.format_utils.fmt_ta(td, 'chandelier_long', 8)} Short:{self.format_utils.fmt_ta(td, 'chandelier_short', 8)}"
        )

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

    def _format_td_setup(self, td: dict) -> str:

        td_seq = td.get("td_setup")
        if td_seq is None:
            return ""

        td_val = get_last_valid_value(td_seq)
        if td_val is None:
            return ""
        if td_val > 0:
            count = int(abs(td_val))
            return f" | TD Setup:{count}↑⚠️" if count >= 8 else f" | TD Setup:{count}↑" if count >= 1 else ""
        if td_val < 0:
            count = int(abs(td_val))
            return f" | TD Setup:{count}↓⚠️" if count >= 8 else f" | TD Setup:{count}↓" if count >= 1 else ""
        return ""

    def _format_sma_structure(self, td: dict, timeframe: str, closed_price: float) -> str:

        sma_50_val = get_last_valid_value(td.get("sma_50"))
        sma_200_val = get_last_valid_value(td.get("sma_200"))
        sma_parts = []
        for period, value in ((20, get_last_valid_value(td.get("sma_20"))), (50, sma_50_val), (200, sma_200_val)):
            if value is None or not 0 < value < math.inf:
                continue
            gap = f" (close vs SMA: {(closed_price - value) / value * 100:+.2f}%)" if 0 < closed_price < math.inf else ""
            sma_parts.append(f"{period}:{self.format_utils.fmt(value, 8)}{gap}")

        if not sma_parts:
            return ""

        cross_signal = ""
        if (
            sma_50_val is not None and sma_200_val is not None
            and 0 < sma_50_val < math.inf and 0 < sma_200_val < math.inf
        ):
            pct_diff = ((sma_50_val - sma_200_val) / sma_200_val) * 100
            if sma_50_val > sma_200_val:
                cross_signal = f" | 50>200 (+{pct_diff:.1f}%)"
            else:
                cross_signal = f" | 50<200 ({pct_diff:.1f}%)"

        return f"- SMAs ({timeframe} candles): {' '.join(sma_parts)}{cross_signal}"

    def _format_vwap_token(self, td: dict, current_price: float | None) -> str:

        vwap = get_last_valid_value(td.get("vwap"))
        window = f"{TechnicalCalculator.PRICE_AVERAGE_WINDOW} bars"
        if vwap is None or vwap <= 0 or not math.isfinite(vwap):
            return f"{self.format_utils.fmt_ta(td, 'vwap', 8)} ({window})"
        text = self.format_utils.fmt(vwap, 8)
        if current_price is None or not math.isfinite(current_price):
            return f"{text} ({window})"
        delta = (current_price - vwap) / vwap * 100
        if not delta:
            return f"{text} ({window}; price at VWAP)"
        side = "above" if delta > 0 else "below"
        return f"{text} ({window}; price {delta:+.2f}% {side})"

    def _format_ichimoku_signal(self, td: dict, current_price: float) -> str:

        span_a = td.get("ichimoku_span_a")
        span_b = td.get("ichimoku_span_b")

        if span_a is None or span_b is None:
            return ""

        span_a_val = get_last_valid_value(span_a)
        span_b_val = get_last_valid_value(span_b)

        if span_a_val is None or span_b_val is None:
            return ""

        cloud_top = max(span_a_val, span_b_val)
        cloud_bottom = min(span_a_val, span_b_val)

        if current_price > cloud_top:
            return " | Ichi:☁️↑"
        if current_price < cloud_bottom:
            return " | Ichi:☁️↓"
        return " | Ichi:☁️="

    BOUNDED_OSCILLATORS = frozenset([
        "rsi", "stoch_k", "stoch_d", "mfi", "williams_r",
        "cci", "bb_percent_b", "adx", "plus_di", "minus_di",
        "choppiness", "uo", "rmi",
    ])

    def _format_temporal_array(self, td: dict, key: str, lookback: int, decimals: int) -> str:

        indicator_data = td.get(key)
        if indicator_data is None:
            return ""
        if not isinstance(indicator_data, np.ndarray):
            return ""
        last_n = get_last_n_valid(indicator_data, lookback)
        if len(last_n) < 2:
            return ""
        delta = float(last_n[-1] - last_n[0])
        delta_sign = "+" if delta >= 0 else ""
        if key in self.BOUNDED_OSCILLATORS:
            delta_pct = abs(delta)
        elif abs(last_n[0]) > 0.0001:
            delta_pct = abs(delta / last_n[0]) * 100
        else:
            delta_pct = abs(delta) * 100
        if key == "bb_percent_b":
            threshold_pct = 0.05
        elif key in ["rsi", "stoch_k", "stoch_d", "mfi", "cci"]:
            threshold_pct = 3.0
        else:
            threshold_pct = 5.0
        if delta_pct >= threshold_pct:
            trend_text = "↑" if delta > 0 else "↓"
        else:
            trend_text = "→"
        return f" ({trend_text} {delta_sign}{delta:.{decimals}f} over {len(last_n)} bars)"

    def _format_choppiness(self, td: dict) -> str:

        chop = td.get("choppiness")
        if chop is None:
            return ""
        chop_val = get_last_valid_value(chop)
        if chop_val is None:
            return ""
        if chop_val > 61.8:
            state = "Chop"
        elif chop_val < 38.2:
            state = "Trend"
        else:
            state = "Transition"
        return f"- Choppiness:{chop_val:.2f} ({state})"

