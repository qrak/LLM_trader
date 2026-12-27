

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

from src.trading.threshold_defaults import apply_defaults
from src.utils.data_utils import get_indicator_value

if TYPE_CHECKING:
    from src.analyzer.analysis_context import AnalysisContext
    from src.analyzer.formatters.level_ladder_formatter import PriceLevelLadderFormatter


class NearestLevelValidator:
    PRICE_TOLERANCE_RELATIVE = 1e-4

    def __init__(self, ladder_formatter: PriceLevelLadderFormatter) -> None:

        self.ladder_formatter = ladder_formatter

    def validate(
        self,
        response: dict[str, Any],
        context: AnalysisContext | None,
        adx_strong_threshold: float | None = None,
    ) -> dict[str, Any] | None:

        analysis = response.get("analysis")
        if context is None or not isinstance(analysis, dict):
            return None
        price = context.current_price
        timeframe = context.timeframe
        if not isinstance(price, (int, float)) or not math.isfinite(price) or price <= 0 or not timeframe:
            return None
        support, resistance = self.ladder_formatter.nearest_qualifying_levels(
            context, timeframe, float(price)
        )
        if support is None and resistance is None:
            return None
        threshold = (
            apply_defaults(None)["adx_strong_threshold"]
            if adx_strong_threshold is None
            else adx_strong_threshold
        )
        mismatches = self._mismatches(
            response, analysis, support, resistance, context, timeframe, float(price), threshold
        )
        check: dict[str, Any] = {
            "nearest_support": self._describe(support),
            "nearest_resistance": self._describe(resistance),
            "mismatches": mismatches,
        }
        analysis["nearest_level_check"] = check
        return check

    def _mismatches(
        self,
        response: dict[str, Any],
        analysis: dict[str, Any],
        support: tuple[float, list[str]] | None,
        resistance: tuple[float, list[str]] | None,
        context: AnalysisContext,
        timeframe: str,
        price: float,
        adx_strong_threshold: float | None,
    ) -> list[dict[str, Any]]:

        claims: list[tuple[str, float, str]] = []
        signal = str(analysis.get("signal") or "").upper()
        target = analysis.get("take_profit")
        if signal in ("BUY", "SELL") and isinstance(target, (int, float)):
            claims.append(("LONG" if signal == "BUY" else "SHORT", float(target), "analysis"))
        for scenario in response.get("ev_scenarios") or []:
            if not isinstance(scenario, dict):
                continue
            side = str(scenario.get("side") or "").upper()
            target = scenario.get("take_profit")
            if side in ("LONG", "SHORT") and isinstance(target, (int, float)):
                claims.append((side, float(target), "ev_scenarios"))
        mismatches = []
        seen: set[tuple[str, float]] = set()
        for side, claimed, origin in claims:
            nearest = resistance if side == "LONG" else support
            if nearest is None or not math.isfinite(claimed):
                continue
            if self._is_boundary_fade(context, price, side, claimed, adx_strong_threshold):
                continue
            if self._trend_breakout(context, side, adx_strong_threshold):
                levels = self.ladder_formatter.nearest_qualifying_levels(
                    context, timeframe, price, structural=True
                )
                nearest = levels[1 if side == "LONG" else 0] or nearest
            level, sources = nearest
            if not self._skips_level(side, claimed, level):
                continue
            key = (side, claimed)
            if key in seen:
                continue
            seen.add(key)
            mismatches.append({
                "side": side,
                "origin": origin,
                "claimed_tp": claimed,
                "nearest": level,
                "sources": sources,
            })
        return mismatches

    def _trend_breakout(self, context: Any, side: str, threshold: float | None) -> bool:

        rows = getattr(context, "ohlcv_candles", None)
        if rows is None or len(rows) < 2 or threshold is None or not math.isfinite(threshold):
            return False
        td = context.technical_data
        chop, adx, plus, minus = (
            self._finite(get_indicator_value(td, key)) for key in ("choppiness", "adx", "plus_di", "minus_di")
        )
        if chop is None or adx is None or plus is None or minus is None:
            return False
        if round(chop, 2) >= self.ladder_formatter.TRANSITIONAL_CHOPPINESS or round(adx, 2) < threshold:
            return False
        prev, last = rows[-2:]
        if len(prev) < 6 or len(last) < 6 or not last[5] > prev[5] >= 0:
            return False
        if side == "LONG":
            return bool(round(plus, 2) > round(minus, 2) and last[4] > prev[2])
        return bool(round(minus, 2) > round(plus, 2) and last[4] < prev[3])

    def _is_boundary_fade(
        self,
        context: AnalysisContext,
        price: float,
        side: str,
        claimed: float,
        adx_strong_threshold: float | None,
    ) -> bool:

        eligibility = self.ladder_formatter.boundary_fade_eligibility(
            context, adx_strong_threshold
        )
        row = eligibility.get(side)
        if not row or not row["eligible"]:
            return False
        target = row["target"]
        if math.isclose(claimed, target, rel_tol=self.PRICE_TOLERANCE_RELATIVE, abs_tol=1e-12):
            return True
        distance = self.ladder_formatter.BOUNDARY_FADE_CAP_ATR * row["atr"]
        if abs(target - price) <= distance:
            return False
        cap = price + distance if side == "LONG" else price - distance
        return math.isclose(claimed, cap, rel_tol=self.PRICE_TOLERANCE_RELATIVE, abs_tol=1e-12)

    def _skips_level(self, side: str, claimed: float, level: float) -> bool:

        if math.isclose(claimed, level, rel_tol=self.PRICE_TOLERANCE_RELATIVE, abs_tol=1e-12):
            return False
        decimals = self._decimals(level)
        claimed_rounded = round(claimed, decimals)
        level_rounded = round(level, decimals)
        if side == "LONG":
            return claimed_rounded > level_rounded
        return claimed_rounded < level_rounded

    def _decimals(self, level: float) -> int:

        text = self.ladder_formatter.format_utils.fmt_price(level, grouping=False)
        _, _, fraction = text.partition(".")
        return len(fraction)

    @staticmethod
    def _describe(level: tuple[float, list[str]] | None) -> dict[str, Any] | None:

        if level is None:
            return None
        return {"price": level[0], "sources": level[1]}

    @staticmethod
    def _finite(value: Any) -> float | None:

        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        value = float(value)
        return value if math.isfinite(value) else None
