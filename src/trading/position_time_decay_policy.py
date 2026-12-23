from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, datetime

from .data_models import MarketConditions, Position


@dataclass(frozen=True, slots=True)
class TimeDecayStatus:
    age_candles: float
    stage: str
    reason: str
    force_close: bool
    counter_trend: bool


class PositionTimeDecayPolicy:
    REVIEW_CANDLES = 3.0
    STALE_CANDLES = 6.0
    NO_PROGRESS_CANDLES = 3.0
    JUSTIFY_CANDLES = 9.0
    FORCE_CLOSE_CANDLES = 12.0
    TREND_CONFIRM_ADX = 25.0

    @staticmethod
    def _aware(value: datetime | None) -> datetime | None:
        if not isinstance(value, datetime):
            return None
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value.astimezone(UTC)

    @staticmethod
    def _trend_for(direction: str) -> str:
        return "BULLISH" if direction == "LONG" else "BEARISH"

    @staticmethod
    def _opposite_trend(direction: str) -> str:
        return "BEARISH" if direction == "LONG" else "BULLISH"

    def _counter_trend(self, position: Position) -> bool:
        trend = str(position.trend_direction_at_entry or "").upper()
        return trend == self._opposite_trend(position.direction)

    def _progress_time(self, position: Position) -> datetime | None:
        return self._aware(position.max_profit_at) or self._aware(position.entry_time)

    def _trend_flipped_and_locked(
        self,
        position: Position,
        market_conditions: MarketConditions | None,
        breakeven_price: float | None,
    ) -> bool:
        if market_conditions is None or breakeven_price is None:
            return False
        trend = str(market_conditions.trend_direction or "").upper()
        if trend != self._trend_for(position.direction):
            return False
        try:
            adx = float(market_conditions.adx)
        except (TypeError, ValueError, OverflowError):
            return False
        if not math.isfinite(adx) or adx < self.TREND_CONFIRM_ADX:
            return False
        if position.direction == "LONG":
            return position.stop_loss >= breakeven_price
        return position.stop_loss <= breakeven_price

    def evaluate(
        self,
        position: Position,
        *,
        now: datetime,
        timeframe_minutes: int,
        market_conditions: MarketConditions | None = None,
        breakeven_price: float | None = None,
    ) -> TimeDecayStatus:
        if timeframe_minutes <= 0:
            raise ValueError("timeframe_minutes must be positive")
        entered = self._aware(position.entry_time)
        if entered is None:
            raise ValueError("position entry_time must be a datetime")
        current = now.replace(tzinfo=UTC) if now.tzinfo is None else now.astimezone(UTC)
        age_seconds = max(0.0, (current - entered).total_seconds())
        age_candles = age_seconds / (timeframe_minutes * 60.0)
        counter_trend = self._counter_trend(position)
        if not counter_trend:
            return TimeDecayStatus(
                age_candles=age_candles,
                stage="trend_following",
                reason="Time decay force-close applies to counter-trend positions; trend-following positions still need a valid thesis.",
                force_close=False,
                counter_trend=False,
            )
        progress_at = self._progress_time(position)
        if progress_at is not None:
            no_progress_seconds = max(0.0, (current - progress_at).total_seconds())
            no_progress_candles = no_progress_seconds / (timeframe_minutes * 60.0)
        else:
            no_progress_candles = age_candles
        if age_candles >= self.FORCE_CLOSE_CANDLES:
            if self._trend_flipped_and_locked(position, market_conditions, breakeven_price):
                return TimeDecayStatus(
                    age_candles=age_candles,
                    stage="trend_exception",
                    reason=(
                        "Trend flipped in favor of the position with confirmed ADX and profit already locked; "
                        "the counter-trend position may remain open."
                    ),
                    force_close=False,
                    counter_trend=True,
                )
            return TimeDecayStatus(
                age_candles=age_candles,
                stage="force_close",
                reason=(
                    f"Counter-trend position is {age_candles:.1f} candles old (limit {self.FORCE_CLOSE_CANDLES:g}); "
                    "the thesis did not become a confirmed trend with locked profit."
                ),
                force_close=True,
                counter_trend=True,
            )
        if age_candles >= self.JUSTIFY_CANDLES:
            return TimeDecayStatus(
                age_candles=age_candles,
                stage="justify",
                reason=(
                    f"Counter-trend position is {age_candles:.1f} candles old; holding requires fresh evidence "
                    "and locked profit, otherwise CLOSE."
                ),
                force_close=False,
                counter_trend=True,
            )
        if age_candles >= self.STALE_CANDLES and no_progress_candles >= self.NO_PROGRESS_CANDLES:
            return TimeDecayStatus(
                age_candles=age_candles,
                stage="stale",
                reason=(
                    f"No new profit extreme for {no_progress_candles:.1f} candles after {age_candles:.1f} candles; "
                    "consider closing the counter-trend position."
                ),
                force_close=False,
                counter_trend=True,
            )
        if age_candles >= self.REVIEW_CANDLES:
            return TimeDecayStatus(
                age_candles=age_candles,
                stage="review",
                reason="Reassess whether the counter-trend thesis still has a valid path and whether holding still merits capital.",
                force_close=False,
                counter_trend=True,
            )
        return TimeDecayStatus(
            age_candles=age_candles,
            stage="fresh",
            reason="Counter-trend position is still within its initial three-candle review window.",
            force_close=False,
            counter_trend=True,
        )

    @classmethod
    def prompt_rule_text(cls) -> str:
        return (
            "TIME DECAY: a counter-trend position is reviewed at 3 candles, considered for closure after 6 candles "
            "with no new profit extreme for 3 candles, must justify holding with fresh evidence at 9 candles, and is "
            f"closed automatically at {cls.FORCE_CLOSE_CANDLES:g} candles unless the trend flipped in its favor with "
            f"ADX >= {cls.TREND_CONFIRM_ADX:g} and the stop already locks profit. HOLD must explain why the position "
            "still deserves capital, not merely that SL/TP were untouched."
        )
