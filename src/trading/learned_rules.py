from __future__ import annotations

from typing import Any

from .brain_patterns import (
    adx_bucket_for_value,
    is_non_trending_regime_values,
    rule_scope_matches,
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
        for rule in rules:
            meta = dict(rule.get("metadata") or {})
            rule_type = str(meta.get("rule_type") or "best_practice")
            if rule_type not in self.ENFORCED_TYPES:
                continue
            declared_direction = str(meta.get("direction") or "").upper()
            if rule_type == "anti_pattern":
                if not declared_direction or declared_direction != requested:
                    continue
                if rule_scope_matches(meta, trend, adx_bucket) is not True:
                    continue
                return rule
            if declared_direction and declared_direction != requested:
                continue
            if rule_scope_matches(meta, trend, adx_bucket) is False:
                continue
            rule_confidence = str(meta.get("entry_confidence") or "").upper()
            if not rule_confidence or rule_confidence != requested_confidence:
                continue
            if not is_non_trending_regime_values(
                trend, getattr(conditions, "adx", 0.0), getattr(conditions, "choppiness", None)
            ):
                continue
            return rule
        return None
