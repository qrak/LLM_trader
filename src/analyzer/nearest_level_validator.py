

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.analyzer.analysis_context import AnalysisContext
    from src.analyzer.formatters.level_ladder_formatter import PriceLevelLadderFormatter


class NearestLevelValidator:
    PRICE_TOLERANCE_RELATIVE = 1e-4
    NON_LEVEL_PREFIXES = (
        "1x ATR SL floor",
        "SMA",
        "VWAP",
        "TWAP",
        "Bollinger",
        "Keltner",
        "Parabolic SAR",
        "Chandelier",
        "Ichimoku",
    )
    def __init__(self, ladder_formatter: PriceLevelLadderFormatter) -> None:

        self.ladder_formatter = ladder_formatter

    def validate(self, response: dict[str, Any], context: AnalysisContext | None) -> dict[str, Any] | None:

        analysis = response.get("analysis")
        if context is None or not isinstance(analysis, dict):
            return None
        price = context.current_price
        timeframe = context.timeframe
        if not isinstance(price, (int, float)) or not math.isfinite(price) or price <= 0 or not timeframe:
            return None
        support, resistance = self._nearest_levels(context, timeframe, float(price))
        if support is None and resistance is None:
            return None
        mismatches = self._mismatches(response, analysis, support, resistance)
        check: dict[str, Any] = {
            "nearest_support": self._describe(support),
            "nearest_resistance": self._describe(resistance),
            "mismatches": mismatches,
        }
        analysis["nearest_level_check"] = check
        return check

    def _nearest_levels(
        self, context: AnalysisContext, timeframe: str, price: float
    ) -> tuple[tuple[float, list[str]] | None, tuple[float, list[str]] | None]:

        below: list[tuple[float, list[str]]] = []
        above: list[tuple[float, list[str]]] = []
        for value, sources in self.ladder_formatter.grouped_levels(context, timeframe).values():
            qualifying = [source for source in sources if not source.startswith(self.NON_LEVEL_PREFIXES)]
            if not qualifying:
                continue
            if value < price:
                below.append((value, qualifying))
            elif value > price:
                above.append((value, qualifying))
        support = max(below, key=lambda row: row[0]) if below else None
        resistance = min(above, key=lambda row: row[0]) if above else None
        return support, resistance

    def _mismatches(
        self,
        response: dict[str, Any],
        analysis: dict[str, Any],
        support: tuple[float, list[str]] | None,
        resistance: tuple[float, list[str]] | None,
    ) -> list[dict[str, Any]]:

        claims: list[tuple[str, float, str]] = []
        for scenario in response.get("ev_scenarios") or []:
            if not isinstance(scenario, dict):
                continue
            side = str(scenario.get("side") or "").upper()
            target = scenario.get("take_profit")
            if side in ("LONG", "SHORT") and isinstance(target, (int, float)):
                claims.append((side, float(target), "ev_scenarios"))
        signal = str(analysis.get("signal") or "").upper()
        target = analysis.get("take_profit")
        if signal in ("BUY", "SELL") and isinstance(target, (int, float)):
            claims.append(("LONG" if signal == "BUY" else "SHORT", float(target), "analysis"))
        mismatches = []
        seen: set[tuple[str, float]] = set()
        for side, claimed, origin in claims:
            nearest = resistance if side == "LONG" else support
            if nearest is None or not math.isfinite(claimed):
                continue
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

        text = self.ladder_formatter.format_utils.fmt(level)
        _, _, fraction = text.partition(".")
        return len(fraction)

    @staticmethod
    def _describe(level: tuple[float, list[str]] | None) -> dict[str, Any] | None:

        if level is None:
            return None
        return {"price": level[0], "sources": level[1]}
