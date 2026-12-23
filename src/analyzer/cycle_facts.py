

from __future__ import annotations

import math
from typing import Any

from src.trading.data_models import TradeDecision
from src.trading.lifecycle import CycleState

from .analysis_context import AnalysisContext
from .formatters.technical_formatter import TechnicalFormatter


class CycleFacts:
    INDICATOR_KEYS = ("adx", "plus_di", "minus_di", "choppiness", "rsi", "atr_percent", "macd_hist")

    @staticmethod
    def number(value: Any) -> float | None:

        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        number = float(value)
        return number if math.isfinite(number) else None

    @staticmethod
    def text(value: Any, limit: int) -> str | None:

        if value is None:
            return None
        text = " ".join(str(value).split())
        return text[:limit] if text else None

    @classmethod
    def outcome_action(
        cls,
        decision: TradeDecision | None,
        cycle_state: CycleState | str | None,
        cycle_detail: str | None,
    ) -> str | None:

        if decision is not None:
            return decision.action
        if cycle_detail == "paper_close":
            return "CLOSE"
        if str(cycle_state) == CycleState.DECIDED and cycle_detail == "hold":
            return "HOLD"
        return None

    @classmethod
    def build(
        cls,
        context: AnalysisContext | None,
        result: dict[str, Any],
        decision: TradeDecision | None,
        intent_state: str | None,
        cycle_state: CycleState | str | None,
        cycle_detail: str | None,
    ) -> dict[str, Any]:

        technical_data = result.get("technical_data") or (
            context.technical_data if context is not None else None
        ) or {}
        indicators: dict[str, float] = {}
        if isinstance(technical_data, dict):
            for key in cls.INDICATOR_KEYS:
                number = cls.number(technical_data.get(key))
                if number is not None:
                    indicators[key] = number
        prompt_metadata = result.get("prompt_metadata") or {}
        prompt_version = (
            prompt_metadata.get("prompt_version") if isinstance(prompt_metadata, dict) else None
        )
        return {
            "price": cls.number(context.current_price) if context is not None else None,
            "candle": (
                TechnicalFormatter.closed_candle_facts(context.ohlcv_candles)
                if context is not None else None
            ),
            "indicators": indicators,
            "prompt_version": prompt_version if isinstance(prompt_version, str) else None,
            "outcome": {
                "action": cls.outcome_action(decision, cycle_state, cycle_detail),
                "cycle_state": str(cycle_state) if cycle_state is not None else None,
                "cycle_detail": cls.text(cycle_detail, 160),
                "intent_state": cls.text(intent_state, 80),
            },
        }
