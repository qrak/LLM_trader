
import math
from typing import TYPE_CHECKING

from src.logger.logger import Logger

if TYPE_CHECKING:
    from src.utils.format_utils import FormatUtils


class LongTermFormatter:
    def __init__(self, logger: Logger | None = None, format_utils: "FormatUtils | None" = None):

        self.logger = logger
        if format_utils is None:
            raise ValueError("format_utils is required for LongTermFormatter")
        self.format_utils = format_utils

    def format_long_term_analysis(self, long_term_data: dict, current_price: float | None = None) -> str:

        if not long_term_data:
            return ""
        lines = [
            *self._daily_indicator_lines(long_term_data),
            *self._sma_position_lines(long_term_data, current_price),
            *self._cloud_lines(long_term_data, current_price),
            *self._macro_lines(long_term_data),
            *self._volume_sma_lines(long_term_data),
        ]
        return "\n".join(f"- {line}" for line in lines)

    SMA_PERIODS = (20, 50, 100, 200)
    VOLUME_SMA_PERIODS = (20, 50)

    @staticmethod
    def _measurement(value: float | None) -> float | None:

        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
            return float(value)
        return None

    @staticmethod
    def _zone(value: float, low: float, high: float) -> str:

        return "oversold" if value < low else "overbought" if value > high else "neutral"

    def _daily_indicator_lines(self, data: dict) -> list[str]:

        lines = []
        rsi = self._measurement(data.get("daily_rsi"))
        if rsi is not None:
            lines.append(f"RSI(14) daily: {rsi:.2f} | zone {self._zone(rsi, 30, 70)} (oversold <30, overbought >70)")
        stoch = self._measurement(data.get("daily_stoch_k"))
        if stoch is not None:
            lines.append(f"Stochastic %K daily: {stoch:.2f} | zone {self._zone(stoch, 20, 80)} (oversold <20, overbought >80)")
        line = self._measurement(data.get("daily_macd_line"))
        signal = self._measurement(data.get("daily_macd_signal"))
        if line is not None and signal is not None:
            side = "above" if line > signal else "below" if line < signal else "at"
            sign = "above zero" if line > 0 else "below zero" if line < 0 else "at zero"
            lines.append(f"MACD daily: line {line:.2f} | signal {signal:.2f} | line {side} signal, {sign}")
        adx = self._measurement(data.get("daily_adx"))
        if adx is not None:
            strength = (
                "weak/no trend" if adx < 25 else "strong trend" if adx < 50
                else "very strong trend" if adx < 75 else "extremely strong trend"
            )
            lines.append(f"ADX(14) daily: {adx:.2f} = {strength} (<25 weak, 25-50 strong, 50-75 very strong)")
        return lines

    def _sma_position_lines(self, data: dict, price: float | None) -> list[str]:

        sma_values = data.get("sma_values") or {}
        items = []
        for period in self.SMA_PERIODS:
            sma = self._measurement(sma_values.get(period))
            if sma and price:
                items.append(f"SMA{period} daily {(price - sma) / sma * 100:+.2f}%")
        return ["live price vs " + " | ".join(items)] if items else []

    def _cloud_lines(self, data: dict, price: float | None) -> list[str]:

        span_a = self._measurement(data.get("daily_ichimoku_span_a"))
        span_b = self._measurement(data.get("daily_ichimoku_span_b"))
        if span_a is None or span_b is None or not price:
            return []
        position = "above" if price > max(span_a, span_b) else "below" if price < min(span_a, span_b) else "inside"
        return [f"live price vs Ichimoku cloud daily: {position}"]

    def _macro_lines(self, data: dict) -> list[str]:

        macro = data.get("macro_trend") or {}
        if not macro:
            return []
        parts = [f"macro trend (daily SMAs): {macro.get('trend_direction', 'Neutral')}"]
        change = self._measurement(macro.get("long_term_price_change_pct"))
        if change is not None:
            parts.append(f"365D price change {change:+.2f}%")
        parts.append(f"SMA alignment {macro.get('sma_alignment', 'Mixed')}")
        pair = self._daily_sma_pair_distance(data.get("sma_values"))
        relation = macro.get("sma_50_vs_200", "Neutral")
        parts.append(f"SMA50 daily vs SMA200 daily: {relation}" + (f" ({pair:+.2f}%)" if pair is not None else ""))
        if macro.get("golden_cross"):
            parts.append("golden cross detected")
        elif macro.get("death_cross"):
            parts.append("death cross detected")
        return [" | ".join(parts)]

    def _volume_sma_lines(self, data: dict) -> list[str]:

        values = data.get("volume_sma_values") or {}
        items = [
            f"volume SMA{period} daily {self.format_utils.fmt(value)}"
            for period in self.VOLUME_SMA_PERIODS
            if (value := self._measurement(values.get(period))) is not None
        ]
        return [" | ".join(items)] if items else []

    @classmethod
    def _daily_sma_pair_distance(cls, sma_values: dict | None) -> float | None:

        sma_50 = cls._measurement((sma_values or {}).get(50))
        sma_200 = cls._measurement((sma_values or {}).get(200))
        if sma_50 is None or sma_200 is None or not math.isfinite(sma_50) or not math.isfinite(sma_200):
            return None
        if sma_200 == 0:
            return None
        return (sma_50 - sma_200) / sma_200 * 100

    def _format_weekly_macro_section(self, weekly_macro: dict, current_price: float | None = None) -> str:

        if not weekly_macro:
            return ""
        lines = [(
            f"weekly trend (closed weekly candles only): {weekly_macro.get('trend_direction', 'Neutral')} "
            f"(confidence {weekly_macro.get('confidence_score', 0)}%)"
        )]
        if weekly_macro.get("cycle_phase"):
            lines.append(f"market cycle phase: {weekly_macro['cycle_phase']}")
        sma_200w = weekly_macro.get("sma_200w")
        distance = weekly_macro.get("distance_from_200w_sma_pct")
        readings = []
        if current_price and sma_200w:
            readings.append(f"live price {(current_price - sma_200w) / sma_200w * 100:+.1f}%")
        if distance is not None and sma_200w:
            readings.append(f"last closed weekly close {distance:+.1f}%")
        if readings:
            lines.append("vs SMA200 weekly: " + " | ".join(readings))
        for key, label in (("golden_cross", "golden cross"), ("death_cross", "death cross")):
            if weekly_macro.get(key):
                lines.append(
                    f"weekly {label}: {weekly_macro.get(key + '_weeks_ago', 0)} weeks ago "
                    f"({weekly_macro.get(key + '_date', 'N/A')})"
                )
        trend = weekly_macro.get("multi_year_trend")
        if trend:
            lines.append(
                f"{trend.get('years_analyzed', 0):.1f}-year price change {trend.get('price_change_pct', 0):+.1f}% "
                f"({trend.get('start_date', 'N/A')} to {trend.get('end_date', 'N/A')})"
            )
        return "\n".join(f"- {line}" for line in lines)
