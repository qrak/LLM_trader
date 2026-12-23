

import math
from dataclasses import dataclass
from typing import Any

from src.utils.format_utils import FormatUtils

from .data_models import Position

MIN_STOP_BUFFER_ATR = 0.5
MIN_STOP_BUFFER_PCT = 0.005
MIN_STOP_BUFFER_TP_SHARE = 0.5
PROFIT_LOCK_TIERS = (
    (3.0, 0.70),
    (2.0, 0.60),
    (1.5, 0.40),
    (1.0, 0.25),
    (0.75, 0.0),
)


@dataclass(slots=True)
class TighteningEvaluation:
    is_tightening: bool
    price_progress: float
    base_min_progress: float
    effective_min_progress: float
    allowed: bool
    source: str
    reason: str


class StopLossTighteningPolicy:
    _SCALPING_CEILING = 60
    _INTRADAY_CEILING = 240
    _SWING_CEILING = 1440

    def __init__(
        self,
        scalping_threshold: float = 0.25,
        intraday_threshold: float = 0.20,
        swing_threshold: float = 0.15,
        position_threshold: float = 0.10,
        floor: float = 0.05,
        ceiling: float = 0.40,
        min_brain_samples: int = 10,
        breakeven_progress: float = 0.0,
        profit_lock_enabled: bool = True,
        fee_percent: float = 0.0,
        slippage_percent: float = 0.0,
    ) -> None:

        self._scalping = scalping_threshold
        self._intraday = intraday_threshold
        self._swing = swing_threshold
        self._position = position_threshold
        self._floor = floor
        self._ceiling = ceiling
        self._min_brain_samples = min_brain_samples
        self._breakeven = breakeven_progress
        self._profit_lock_enabled = profit_lock_enabled
        self._fee_percent = fee_percent
        self._slippage_percent = slippage_percent

    @classmethod
    def from_config(cls, config: Any) -> "StopLossTighteningPolicy":

        return cls(
            scalping_threshold=config.SL_TIGHTENING_SCALPING,
            intraday_threshold=config.SL_TIGHTENING_INTRADAY,
            swing_threshold=config.SL_TIGHTENING_SWING,
            position_threshold=config.SL_TIGHTENING_POSITION,
            floor=config.SL_TIGHTENING_FLOOR,
            ceiling=config.SL_TIGHTENING_CEILING,
            min_brain_samples=config.SL_TIGHTENING_MIN_SAMPLES,
            breakeven_progress=config.SL_BREAKEVEN_PROGRESS,
            profit_lock_enabled=config.SL_PROFIT_LOCK_ENABLED,
            fee_percent=config.TRANSACTION_FEE_PERCENT,
            slippage_percent=config.SLIPPAGE_PERCENT,
        )

    @property
    def breakeven_progress(self) -> float:

        return self._breakeven

    @property
    def profit_lock_enabled(self) -> bool:

        return self._profit_lock_enabled

    def get_base_threshold(self, tf_minutes: int) -> float:

        if tf_minutes < self._SCALPING_CEILING:
            return self._scalping
        if tf_minutes < self._INTRADAY_CEILING:
            return self._intraday
        if tf_minutes < self._SWING_CEILING:
            return self._swing
        return self._position

    def breakeven_floor(self, position: Position, current_price: float | None) -> float | None:

        if self._breakeven <= 0 or not current_price or current_price <= 0:
            return None
        price_progress = self._price_progress(position, current_price)
        if price_progress is None or price_progress < self._breakeven:
            return None
        if abs(position.entry_price - current_price) < self.entry_buffer(position):
            return None
        price = self.breakeven_price(position)
        if position.direction == "SHORT":
            return price if price > current_price else None
        return price if price < current_price else None

    def breakeven_price(self, position: Position) -> float:

        fee_rate = self._fee_percent if math.isfinite(self._fee_percent) else 0.0
        slippage = self._slippage_percent if math.isfinite(self._slippage_percent) else 0.0
        fee_rate = max(0.0, fee_rate)
        slippage = max(0.0, slippage)
        quantity = abs(position.size)
        notional = position.entry_price * quantity
        if quantity <= 0 or notional <= 0:
            return position.entry_price
        entry_fee = position.entry_fee
        if (
            not isinstance(entry_fee, (int, float))
            or isinstance(entry_fee, bool)
            or not math.isfinite(entry_fee)
            or entry_fee < 0
        ):
            entry_fee = notional * fee_rate
        entry_fee = min(entry_fee, notional)
        if position.direction == "SHORT":
            denominator = quantity * (1.0 + fee_rate) * (1.0 + slippage)
            price = (notional - entry_fee) / denominator
        else:
            denominator = quantity * (1.0 - fee_rate) * (1.0 - slippage)
            price = (notional + entry_fee) / denominator if denominator > 0 else position.entry_price
        return price if math.isfinite(price) and price > 0 else position.entry_price

    @staticmethod
    def _initial_risk_fraction(position: Position) -> float | None:
        risk = position.sl_distance_pct
        if isinstance(risk, (int, float)) and not isinstance(risk, bool) and math.isfinite(risk) and risk > 0:
            return float(risk)
        entry = position.entry_price
        stop = position.stop_loss
        if not math.isfinite(entry) or entry <= 0 or not math.isfinite(stop) or stop <= 0:
            return None
        if position.direction == "LONG" and stop < entry:
            return (entry - stop) / entry
        if position.direction == "SHORT" and stop > entry:
            return (stop - entry) / entry
        return None

    def profit_lock_floor(
        self,
        position: Position,
        current_price: float | None,
        *,
        allow_breached: bool = False,
    ) -> float | None:
        if not self._profit_lock_enabled or not current_price or current_price <= 0:
            return None
        if not math.isfinite(current_price) or position.direction not in ("LONG", "SHORT"):
            return None
        if not math.isfinite(position.entry_price) or position.entry_price <= 0:
            return None
        risk_fraction = self._initial_risk_fraction(position)
        if risk_fraction is None:
            return None
        peak_pct = position.max_profit_pct
        if (
            not isinstance(peak_pct, (int, float))
            or isinstance(peak_pct, bool)
            or not math.isfinite(peak_pct)
        ):
            peak_pct = 0.0
        current_pct = position.calculate_pnl(current_price)
        if isinstance(current_pct, (int, float)) and math.isfinite(current_pct):
            peak_pct = max(peak_pct, current_pct)
        if peak_pct <= 0:
            return None
        r_multiple = peak_pct / (risk_fraction * 100.0)
        tier = next((fraction for multiple, fraction in PROFIT_LOCK_TIERS if r_multiple >= multiple), None)
        if tier is None or not math.isfinite(tier):
            return None
        breakeven = self.breakeven_price(position)
        if not math.isfinite(breakeven):
            return None
        if tier == 0.0:
            floor = breakeven
        else:
            move = tier * peak_pct / 100.0 * position.entry_price
            floor = breakeven - move if position.direction == "SHORT" else breakeven + move
        if not math.isfinite(floor) or floor <= 0:
            return None
        if not allow_breached:
            if position.direction == "SHORT" and floor <= current_price:
                return None
            if position.direction == "LONG" and floor >= current_price:
                return None
        return floor

    @classmethod
    def profit_lock_rule_text(cls) -> str:
        tiers = ", ".join(
            f"{multiple:g}R -> {'breakeven after costs' if fraction == 0.0 else f'{fraction:.0%} of peak profit'}"
            for multiple, fraction in reversed(PROFIT_LOCK_TIERS)
        )
        return (
            "PROFIT LOCK (deterministic, enforced by the bot): the stop tightens automatically as peak unrealized "
            f"profit grows in initial-risk multiples: {tiers}. The level is never widened back. "
            "The model may tighten more only through the normal tightening gate; it cannot undo this floor."
        )

    @staticmethod
    def entry_buffer(position: Position) -> float:

        atr = position.atr_at_entry
        if math.isfinite(atr) and atr > 0:
            buffer = MIN_STOP_BUFFER_ATR * atr
        else:
            atr_pct = position.atr_percentage_at_entry
            if math.isfinite(atr_pct) and atr_pct > 0:
                buffer = MIN_STOP_BUFFER_ATR * atr_pct / 100.0 * position.entry_price
            else:
                buffer = MIN_STOP_BUFFER_PCT * position.entry_price
        tp_distance = abs(position.take_profit - position.entry_price)
        if tp_distance <= 0:
            return buffer
        return min(buffer, MIN_STOP_BUFFER_TP_SHARE * tp_distance)

    @staticmethod
    def _inside_entry_buffer(position: Position, stop: float, buffer: float) -> bool:

        if position.direction == "SHORT":
            return stop <= position.entry_price and position.entry_price - stop < buffer
        return stop >= position.entry_price and stop - position.entry_price < buffer

    @staticmethod
    def _price_progress(position: Position, current_price: float) -> float | None:

        tp_distance_total = abs(position.take_profit - position.entry_price)
        if tp_distance_total <= 0:
            return None
        if position.direction == "LONG":
            return (current_price - position.entry_price) / tp_distance_total
        return (position.entry_price - current_price) / tp_distance_total

    def evaluate_update(
        self,
        position: Position,
        proposed_sl: float,
        current_price: float,
        tf_minutes: int,
        brain_thresholds: dict[str, Any] | None = None,
    ) -> TighteningEvaluation:

        direction = position.direction
        old_sl = position.stop_loss

        is_tightening = (
            (direction == "LONG" and proposed_sl > old_sl)
            or (direction == "SHORT" and proposed_sl < old_sl)
        )

        if not is_tightening:
            return TighteningEvaluation(
                is_tightening=False,
                price_progress=0.0,
                base_min_progress=self.get_base_threshold(tf_minutes),
                effective_min_progress=self.get_base_threshold(tf_minutes),
                allowed=True,
                source="config",
                reason="Not a tightening move — SL is widening or unchanged.",
            )

        if not current_price or current_price <= 0:
            base = self.get_base_threshold(tf_minutes)
            return TighteningEvaluation(
                is_tightening=True,
                price_progress=0.0,
                base_min_progress=base,
                effective_min_progress=base,
                allowed=False,
                source="config",
                reason="No valid current price — tightening rejected as a safety measure.",
            )

        price_progress = self._price_progress(position, current_price)
        if price_progress is None:
            base = self.get_base_threshold(tf_minutes)
            return TighteningEvaluation(
                is_tightening=True,
                price_progress=0.0,
                base_min_progress=base,
                effective_min_progress=base,
                allowed=False,
                source="config",
                reason="Cannot compute progress: entry equals take-profit.",
            )

        base = self.get_base_threshold(tf_minutes)
        effective, source = self.resolve_effective_threshold(base, brain_thresholds)

        if price_progress >= effective:
            buffer = self.entry_buffer(position)
            if self._inside_entry_buffer(position, proposed_sl, buffer):
                return TighteningEvaluation(
                    is_tightening=True,
                    price_progress=price_progress,
                    base_min_progress=base,
                    effective_min_progress=effective,
                    allowed=False,
                    source=source,
                    reason=(
                        f"Proposed stop {FormatUtils.fmt_price(proposed_sl)} sits "
                        f"{FormatUtils.fmt_price(abs(proposed_sl - position.entry_price))} from the entry "
                        f"{FormatUtils.fmt_price(position.entry_price)}, inside the {FormatUtils.fmt_price(buffer)} noise buffer. "
                        f"Tightening rejected."
                    ),
                )
            reason = (
                f"Price progress {price_progress:.1%} >= required {effective:.1%} "
                f"(source: {source}). Tightening allowed."
            )
            return TighteningEvaluation(
                is_tightening=True,
                price_progress=price_progress,
                base_min_progress=base,
                effective_min_progress=effective,
                allowed=True,
                source=source,
                reason=reason,
            )

        reason = (
            f"Price progress {price_progress:.1%} < required {effective:.1%} "
            f"(source: {source}). Premature tightening rejected."
        )
        return TighteningEvaluation(
            is_tightening=True,
            price_progress=price_progress,
            base_min_progress=base,
            effective_min_progress=effective,
            allowed=False,
            source=source,
            reason=reason,
        )

    def resolve_effective_threshold(
        self,
        base: float,
        brain_thresholds: dict[str, Any] | None,
    ) -> tuple[float, str]:

        if not brain_thresholds:
            return base, "config"

        sl_tightening = brain_thresholds.get("sl_tightening")
        if not isinstance(sl_tightening, dict):
            return base, "config"

        sample_count = sl_tightening.get("sample_count", 0)
        if sample_count < self._min_brain_samples:
            return base, "config"

        effective_count = sl_tightening.get("effective_sample_count", 0)
        if effective_count is True or effective_count is False:
            return base, "config"
        try:
            effective_count = float(effective_count)
        except (TypeError, ValueError, OverflowError):
            return base, "config"
        if not math.isfinite(effective_count) or effective_count + 1e-9 < self._min_brain_samples:
            return base, "config"

        learned = sl_tightening.get("learned_threshold")
        if learned is None:
            return base, "config"

        try:
            learned_float = float(learned)
        except (TypeError, ValueError):
            return base, "config"

        if not math.isfinite(learned_float):
            return base, "config"
        clamped = max(self._floor, min(self._ceiling, learned_float))
        return clamped, "brain"
