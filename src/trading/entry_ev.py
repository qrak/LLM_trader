from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


class EntryEVError(ValueError):
    pass


@dataclass(frozen=True)
class EntryEVResult:
    side: str
    p_win: float
    entry_price: float
    stop_loss: float
    take_profit: float
    quantity: float
    gross_win: float
    gross_loss: float
    entry_fee: float
    exit_fee_win: float
    exit_fee_loss: float
    net_ev: float
    round_trip_cost_per_unit: float

    @property
    def passes(self) -> bool:
        return self.net_ev > 0.0

    @property
    def net_win(self) -> float:
        return self.gross_win - self.entry_fee - self.exit_fee_win

    @property
    def net_loss(self) -> float:
        return self.gross_loss + self.entry_fee + self.exit_fee_loss

    @property
    def p_be(self) -> float:
        return self.net_loss / (self.net_win + self.net_loss)

    @property
    def margin_pp(self) -> float:
        return (self.p_win - self.p_be) * 100.0

    @property
    def gross_rr(self) -> float:
        return self.gross_win / self.gross_loss

    @property
    def net_rr(self) -> float:
        return self.net_win / self.net_loss

    def round_trip_cost_atr(self, atr: float) -> float | None:
        if not _finite_value(atr) or atr <= 0:
            return None
        return self.round_trip_cost_per_unit / atr

    def diagnostics(self, atr: float) -> dict[str, float | None]:
        cost_atr = self.round_trip_cost_atr(atr)
        return {
            "p_be": round(self.p_be, 4),
            "margin_pp": round(self.margin_pp, 2),
            "gross_rr": round(self.gross_rr, 4),
            "net_rr": round(self.net_rr, 4),
            "round_trip_cost_atr": None if cost_atr is None else round(cost_atr, 4),
        }


class EntryEVGate:
    PAPER_MIN_MARGIN_PP = 5.0

    @classmethod
    def paper_margin_passes(cls, result: EntryEVResult) -> bool:
        return result.margin_pp + 1e-9 >= cls.PAPER_MIN_MARGIN_PP

    @classmethod
    def scenario_p_win(
        cls,
        scenarios: Any,
        *,
        side: str,
        stop_loss: Any,
        take_profit: Any,
    ) -> float:
        if not isinstance(scenarios, list):
            raise EntryEVError("EV gate requires an ev_scenarios list")
        if not cls._positive(stop_loss) or not cls._positive(take_profit):
            raise EntryEVError(f"{side} signal has no usable stop loss/take profit")
        matches = [
            entry for entry in scenarios
            if isinstance(entry, dict)
            and str(entry.get("side") or "").upper() == side
            and cls._same_level(entry.get("stop_loss"), stop_loss)
            and cls._same_level(entry.get("take_profit"), take_profit)
        ]
        if not matches:
            raise EntryEVError(f"no ev_scenarios entry matches {side} signal SL/TP")
        p_win = cls._number(matches[0].get("p_win"))
        if p_win is None or not 0.0 <= p_win <= 1.0:
            raise EntryEVError(f"{side} signal p_win is missing or out of [0, 1]")
        return p_win

    @classmethod
    def evaluate(
        cls,
        *,
        side: str,
        p_win: float,
        entry_price: float,
        stop_loss: float,
        take_profit: float,
        quote_amount: float,
        fee_rate: float,
        slippage_rate: float,
        entry_is_slipped: bool,
    ) -> EntryEVResult:
        side = side.upper()
        if side not in ("LONG", "SHORT"):
            raise EntryEVError(f"unsupported EV side {side}")
        values = (p_win, entry_price, stop_loss, take_profit, quote_amount, fee_rate, slippage_rate)
        if any(not _finite_value(value) for value in values):
            raise EntryEVError("EV inputs must be finite numbers")
        if not 0.0 <= p_win <= 1.0:
            raise EntryEVError("p_win must be in [0, 1]")
        if entry_price <= 0 or stop_loss <= 0 or take_profit <= 0 or quote_amount <= 0:
            raise EntryEVError("EV price levels and quote amount must be positive")
        if fee_rate < 0 or slippage_rate < 0:
            raise EntryEVError("EV fee and slippage rates must be non-negative")
        if side == "LONG" and not stop_loss < entry_price < take_profit:
            raise EntryEVError("LONG levels must satisfy stop < entry < take profit")
        if side == "SHORT" and not take_profit < entry_price < stop_loss:
            raise EntryEVError("SHORT levels must satisfy take profit < entry < stop")

        entry_fill = (
            entry_price
            if entry_is_slipped
            else cls._adverse_fill(entry_price, buying=side == "LONG", slippage=slippage_rate)
        )
        exit_tp = cls._adverse_fill(take_profit, buying=side == "SHORT", slippage=slippage_rate)
        exit_sl = cls._adverse_fill(stop_loss, buying=side == "SHORT", slippage=slippage_rate)
        quantity = quote_amount / entry_fill
        if side == "LONG":
            gross_win = quantity * (exit_tp - entry_fill)
            gross_loss = quantity * (entry_fill - exit_sl)
        else:
            gross_win = quantity * (entry_fill - exit_tp)
            gross_loss = quantity * (exit_sl - entry_fill)
        entry_fee = quote_amount * fee_rate
        exit_fee_win = quantity * exit_tp * fee_rate
        exit_fee_loss = quantity * exit_sl * fee_rate
        net_ev = (
            p_win * (gross_win - exit_fee_win)
            - (1.0 - p_win) * (gross_loss + exit_fee_loss)
            - entry_fee
        )
        round_trip_cost_per_unit = 2.0 * (fee_rate + slippage_rate) * entry_fill
        return EntryEVResult(
            side=side,
            p_win=p_win,
            entry_price=entry_fill,
            stop_loss=stop_loss,
            take_profit=take_profit,
            quantity=quantity,
            gross_win=gross_win,
            gross_loss=gross_loss,
            entry_fee=entry_fee,
            exit_fee_win=exit_fee_win,
            exit_fee_loss=exit_fee_loss,
            net_ev=net_ev,
            round_trip_cost_per_unit=round_trip_cost_per_unit,
        )

    @staticmethod
    def _adverse_fill(price: float, *, buying: bool, slippage: float) -> float:
        return price * (1.0 + slippage) if buying else price * (1.0 - slippage)

    @staticmethod
    def _number(value: Any) -> float | None:
        if isinstance(value, bool) or value is None:
            return None
        if isinstance(value, str):
            try:
                value = float(value.strip())
            except ValueError:
                return None
        if not isinstance(value, (int, float)):
            return None
        number = float(value)
        return number if math.isfinite(number) else None

    @staticmethod
    def _positive(value: Any) -> bool:
        number = EntryEVGate._number(value)
        return number is not None and number > 0

    @staticmethod
    def _same_level(value: Any, reference: Any) -> bool:
        left = EntryEVGate._number(value)
        right = EntryEVGate._number(reference)
        return left is not None and right is not None and math.isclose(left, right, rel_tol=1e-6, abs_tol=1e-9)


def _finite_value(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
