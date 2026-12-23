from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from .data_models import MarketConditions


@dataclass(frozen=True, slots=True)
class TakeProfitCap:
    category: str
    atr_multiple: float
    atr_percentage: float

    @property
    def max_distance_fraction(self) -> float:
        return self.atr_percentage / 100.0 * self.atr_multiple

    def limit_price(self, direction: str, entry_price: float) -> float:
        distance = entry_price * self.max_distance_fraction
        if direction == "LONG":
            return entry_price + distance
        return entry_price - distance


class TakeProfitPolicy:
    COUNTER_TREND_MEDIUM_ATR = 1.5
    COUNTER_TREND_HIGH_ATR = 2.0
    RANGE_ATR = 2.0
    TREND_ATR = 3.0
    BREAKOUT_ATR = 4.0
    BREAKOUT_ADX = 30.0
    RANGE_CHOPPINESS = 61.8
    TREND_CHOPPINESS = 38.2

    @staticmethod
    def _finite_positive(value: Any) -> float | None:
        if isinstance(value, bool):
            return None
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            return None
        return number if math.isfinite(number) and number > 0 else None

    @staticmethod
    def _conditions_atr_percentage(
        conditions: MarketConditions, entry_price: float | None = None
    ) -> float | None:
        atr_percentage = TakeProfitPolicy._finite_positive(conditions.atr_percentage)
        if atr_percentage is not None:
            return atr_percentage
        atr = TakeProfitPolicy._finite_positive(conditions.atr)
        price = TakeProfitPolicy._finite_positive(entry_price)
        if price is None:
            price = TakeProfitPolicy._finite_positive(conditions.vwap)
        if atr is not None and price is not None:
            return atr / price * 100.0
        return None

    def cap(
        self,
        direction: str,
        confidence: str,
        market_conditions: MarketConditions | None,
        entry_price: float | None = None,
    ) -> TakeProfitCap | None:
        if market_conditions is None:
            return None
        atr_percentage = self._conditions_atr_percentage(market_conditions, entry_price)
        if atr_percentage is None:
            return None
        trend = str(market_conditions.trend_direction or "").upper()
        confidence = str(confidence or "").upper()
        opposing = (
            (direction == "LONG" and trend == "BEARISH")
            or (direction == "SHORT" and trend == "BULLISH")
        )
        if opposing:
            if confidence == "HIGH":
                return TakeProfitCap("counter-trend HIGH", self.COUNTER_TREND_HIGH_ATR, atr_percentage)
            return TakeProfitCap("counter-trend MEDIUM/LOW", self.COUNTER_TREND_MEDIUM_ATR, atr_percentage)
        choppiness = market_conditions.choppiness
        choppiness_value = self._finite_positive(choppiness)
        if trend == "NEUTRAL" or (
            choppiness_value is not None and choppiness_value > self.RANGE_CHOPPINESS
        ):
            return TakeProfitCap("range/mean-reversion", self.RANGE_ATR, atr_percentage)
        aligned = (
            (direction == "LONG" and trend == "BULLISH")
            or (direction == "SHORT" and trend == "BEARISH")
        )
        adx = self._finite_positive(market_conditions.adx) or 0.0
        if aligned and adx >= self.BREAKOUT_ADX and (
            choppiness_value is not None and choppiness_value < self.TREND_CHOPPINESS
        ):
            return TakeProfitCap("aligned breakout", self.BREAKOUT_ATR, atr_percentage)
        return TakeProfitCap("trend continuation", self.TREND_ATR, atr_percentage)

    @classmethod
    def prompt_rule_text(cls) -> str:
        return (
            "Take-profit cap enforced by the bot from entry, using the entry snapshot ATR: "
            f"counter-trend MEDIUM/LOW <= {cls.COUNTER_TREND_MEDIUM_ATR:g} ATR; "
            f"counter-trend HIGH <= {cls.COUNTER_TREND_HIGH_ATR:g} ATR; "
            f"range/mean-reversion <= {cls.RANGE_ATR:g} ATR; "
            f"trend continuation <= {cls.TREND_ATR:g} ATR; "
            f"aligned breakout (ADX >= {cls.BREAKOUT_ADX:g} and choppiness < {cls.TREND_CHOPPINESS:g}) "
            f"<= {cls.BREAKOUT_ATR:g} ATR. A closer structural target wins. A farther target is clipped to "
            "the cap and recorded as friction; the entry must still pass the R/R gate at the clipped TP. "
            "Never widen TP to repair R/R; HOLD instead."
        )
