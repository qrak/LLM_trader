from __future__ import annotations

from typing import Any

from .brain_patterns import (
    adx_bucket_for_value,
    rule_matches_trade_conditions,
)


class LearnedRuleFilter:
    ENFORCED_TYPES = frozenset({"anti_pattern", "ai_mistake"})

    def find_match(
        self,
        rules: list[dict[str, Any]],
        conditions: Any,
        direction: str,
        confidence: str | None = None,
    ) -> dict[str, Any] | None:
        requested = str(direction or "").upper()
        requested_confidence = str(confidence or "").upper()
        try:
            adx_value = float(getattr(conditions, "adx", 0.0))
        except (TypeError, ValueError):
            adx_value = 0.0
        adx_bucket = adx_bucket_for_value(adx_value) if adx_value > 0 else ""
        trend = str(getattr(conditions, "trend_direction", "") or "").upper()
        adx = getattr(conditions, "adx", 0.0)
        choppiness = getattr(conditions, "choppiness", None)
        for rule in rules:
            meta = dict(rule.get("metadata") or {})
            rule_type = str(meta.get("rule_type") or "best_practice")
            if rule_type not in self.ENFORCED_TYPES:
                continue
            if rule_matches_trade_conditions(
                meta,
                direction=requested,
                regime=trend,
                adx_bucket=adx_bucket,
                entry_confidence=requested_confidence,
                adx=adx,
                choppiness=choppiness,
            ):
                return rule
        return None
