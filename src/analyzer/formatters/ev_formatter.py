

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from src.analyzer.ev_diagnostics import EVCalculator, EVInputs, EVScenario
from src.trading.regime_risk_profile import RegimeRiskProfileSelector
from src.utils.data_utils import get_indicator_value
from src.utils.indicator_classifier import resolve_scalar

if TYPE_CHECKING:
    from src.config.loader import Config
    from src.utils.format_utils import FormatUtils


class EVFrameworkFormatter:
    def __init__(self, config: Config, format_utils: FormatUtils) -> None:
        self._config = config
        self._format_utils = format_utils

    def ev_inputs(self, current_capital: float, inference_cost_usd: float = 0.0) -> EVInputs:

        capital = float(current_capital) if isinstance(current_capital, (int, float)) else 0.0
        if not math.isfinite(capital) or capital < 0:
            capital = 0.0
        inference_cost = 0.0
        try:
            candidate = float(inference_cost_usd)
        except (TypeError, ValueError):
            candidate = 0.0
        if math.isfinite(candidate):
            inference_cost = max(0.0, candidate)
        return EVInputs(
            capital=capital,
            fee_percent=float(self._config.TRANSACTION_FEE_PERCENT),
            inference_cost_usd=inference_cost,
        )

    def build_fee_line(self, inputs: EVInputs) -> str:

        side_fee_pct = inputs.fee_percent * 100
        return (
            f"- Round-trip trading fee: {side_fee_pct * 2:.3f}% of position notional "
            f"({side_fee_pct:.3f}% per side)"
        )

    def build_payoff_table(self, inputs: EVInputs, price: float | None, indicators: dict) -> str:

        atr = get_indicator_value(indicators, "atr")
        if price is None or not math.isfinite(price) or price <= 0 or inputs.capital <= 0:
            return ""
        if not isinstance(atr, float) or not math.isfinite(atr) or atr <= 0:
            return ""
        selector = RegimeRiskProfileSelector()
        profile = selector.select_profile(
            choppiness=resolve_scalar(indicators.get("choppiness")),
            atr_percentage=resolve_scalar(indicators.get("atr_percent")) or selector.UNMEASURED_ATR_PCT,
        )
        size = selector.effective_caps(self._config.MAX_POSITION_SIZE)[profile]
        support = get_indicator_value(indicators, "pivot_s1")
        resistance = get_indicator_value(indicators, "pivot_r1")
        rows = []
        fmt = self._format_utils.fmt
        calculator = EVCalculator()
        for side, direction, stop_pivot, target in (
            ("LONG", 1, support, resistance),
            ("SHORT", -1, resistance, support),
        ):
            if not isinstance(target, float) or not math.isfinite(target) or (target - price) * direction <= 0:
                continue
            distance = max(atr, (price - stop_pivot) * direction) if isinstance(stop_pivot, float) else atr
            stop = price - direction * distance
            if not math.isfinite(stop) or stop <= 0 or target <= 0 or (stop - price) * direction >= 0:
                continue
            scenario = EVScenario(side, price, stop, target, size, 0.35)
            result = calculator.evaluate(inputs, scenario)
            span = result.gross_win + result.gross_loss
            if not math.isfinite(span) or span <= 0:
                continue
            break_even = (result.gross_loss + result.cost) / span
            evs = " | ".join(f"{result.net_ev + (p - scenario.p_win) * span:+.2f}" for p in (0.35, 0.45, 0.55))
            rows.append(
                f"| {side} | {fmt(price)} | {fmt(stop)} | {fmt(target)} | {scenario.risk_reward:.2f} "
                f"| {size * 100:g}% | {evs} | {break_even:.2%} |"
            )
        if not rows:
            return ""
        return "\n".join((
            "## PAYOFF TABLE (computed; reference scenarios, see Data Dictionary)",
            "| Side | Entry | SL | TP | R/R | Size | EV at 35% | EV at 45% | EV at 55% | Break-even p |",
            "|---|---|---|---|---|---|---|---|---|---|",
            *rows,
        ))
