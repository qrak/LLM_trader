

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from src.analyzer.ev_diagnostics import EVCalculator, EVInputs, EVScenario
from src.trading.regime_risk_profile import RegimeRiskProfileSelector
from src.utils.data_utils import get_indicator_value
from src.utils.indicator_classifier import resolve_scalar

if TYPE_CHECKING:
    from src.config.loader import Config


class EVFrameworkFormatter:
    def __init__(self, config: Config) -> None:
        self._config = config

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

    def build_ev_framework_section(self, inputs: EVInputs) -> str:

        starting_capital = float(self._config.DEMO_QUOTE_CAPITAL)
        pnl = inputs.capital - starting_capital
        pnl_pct = (pnl / starting_capital) * 100 if starting_capital > 0 else 0.0
        side_fee_pct = inputs.fee_percent * 100
        round_trip_pct = side_fee_pct * 2
        lines = [
            "",
            "## TRADING COSTS",
            "",
            "### Portfolio Status",
            f"- Starting Capital: ${starting_capital:,.2f}",
            f"- Current Capital: ${inputs.capital:,.2f}",
            f"- Realized P&L: ${pnl:+,.2f} ({pnl_pct:+.2f}%)",
            f"- Round-trip trading fee: {round_trip_pct:.3f}% of position notional ({side_fee_pct:.3f}% per side)",
            "",
            "### Scenario Inputs",
            "- ev_scenarios records the sides you evaluated; a scenario is not an order.",
            (
                "- Put the scenario win estimate in ev_scenarios.p_win: the chance of reaching TP before SL. "
                "Base it on confluences, regime and structure. Brain's historical win rate and sample size are not p_win."
            ),
            "",
        ]
        return "\n".join(lines)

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
                f"| {side} | {price:.8g} | {stop:.8g} | {target:.8g} | {scenario.risk_reward:.2f} "
                f"| {size * 100:g}% | {evs} | {break_even:.2%} |"
            )
        if not rows:
            return ""
        return "\n".join((
            "## PAYOFF TABLE (computed)",
            "Illustrative only, not entry setups: analysis reference entry, classic S1/R1 targets, SL at least 1 ATR away, size at profile cap.",
            "Net EV in quote currency includes round-trip fees and estimated inference cost. Break-even p is for net EV=0.",
            (
                "The probabilities are examples, not estimates. These numbers apply only to these levels and size; "
                "use them as context, not an entry rule. Do not recompute or reuse them for different scenarios."
            ),
            "| Side | Entry | SL | TP | R/R | Size | EV at 35% | EV at 45% | EV at 55% | Break-even p |",
            "|---|---|---|---|---|---|---|---|---|---|",
            *rows,
        ))
