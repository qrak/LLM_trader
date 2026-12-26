

import math
from collections import Counter
from typing import Any

from .brain_exit_profiles import ExitProfileResolver


class TradePatternAnalyzer:
    def __init__(self, exit_profiles: ExitProfileResolver):

        self.exit_profiles = exit_profiles

    @staticmethod
    def extract_factor_scores(confluence_factors: tuple) -> dict[str, float]:

        scores: dict[str, float] = {}
        if not confluence_factors:
            return scores
        for factor_name, score in confluence_factors:
            clean_name = factor_name.replace(" ", "_").lower()
            scores[f"{clean_name}_score"] = float(score)
        return scores

    @staticmethod
    def as_float(value: Any, default: float = 0.0) -> float:

        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    def normalize_close_reason(self, reason: Any) -> str:

        normalized = self.exit_profiles.safe_key_part(reason)
        stop_aliases = {
            "stop_loss",
            "stop_loss_hit",
            "hard_stop",
            "hard_stop_loss",
            "soft_stop",
            "soft_stop_loss",
            "emergency_stop",
        }
        if normalized in stop_aliases or ("stop" in normalized and "loss" in normalized):
            return "stop_loss"
        return normalized

    def is_stop_loss_reason(self, reason: Any) -> bool:

        return self.normalize_close_reason(reason) == "stop_loss"

    def adx_bucket_for_meta(self, meta: dict[str, Any]) -> str:

        return adx_bucket_for_value(meta.get("adx_at_entry"))

    @staticmethod
    def adx_level_from_bucket(adx_bucket: str) -> str:

        adx_level_map = {
            "HIGH_ADX": "High ADX",
            "MED_ADX": "Med ADX",
            "LOW_ADX": "Low ADX",
        }
        return adx_level_map.get(adx_bucket, adx_bucket.replace("_", " ").title())

    def meta_values(
        self,
        metas: list[dict[str, Any]],
        key: str,
        *,
        absolute: bool = False,
        positive_only: bool = False,
        non_zero: bool = False,
    ) -> list[float]:

        values: list[float] = []
        for meta in metas:
            if meta.get(key) is None:
                continue
            value = self.as_float(meta.get(key), 0.0)
            if absolute:
                value = abs(value)
            if positive_only and value <= 0.0:
                continue
            if non_zero and value == 0.0:
                continue
            values.append(value)
        return values

    def average_meta(self, metas: list[dict[str, Any]], key: str, **filters: Any) -> float:

        values = self.meta_values(metas, key, **filters)
        return sum(values) / len(values) if values else 0.0

    def compute_loss_diagnostics(self, losses: list[dict[str, Any]]) -> dict[str, float]:

        alignment_values = [meta.get("timeframe_alignment") for meta in losses if meta.get("timeframe_alignment")]
        mixed_count = sum(1 for value in alignment_values if value in ("MIXED", "DIVERGENT"))
        return {
            "avg_adx": self.average_meta(losses, "adx_at_entry"),
            "avg_rr": self.average_meta(losses, "rr_ratio"),
            "avg_loss_mfe": self.average_meta(losses, "max_profit_pct", positive_only=True),
            "mixed_alignment_ratio": mixed_count / len(alignment_values) if alignment_values else 0.0,
        }

    @staticmethod
    def build_rule_metadata(
        rule_type: str,
        source_pattern: str,
        metrics: dict[str, Any],
        **extra: Any,
    ) -> dict[str, Any]:

        metadata = {
            "rule_type": rule_type,
            "source_pattern": source_pattern,
            "source_trades": metrics["total"],
            "wins": metrics["wins"],
            "losses": metrics["losses"],
            "win_rate": round(metrics["win_rate"] * 100, 1),
            "loss_rate": round(metrics["loss_rate"] * 100, 1),
            "avg_pnl_pct": round(metrics["avg_pnl"], 2),
            "profit_factor": round(min(metrics["profit_factor"], 99.0), 2),
            "expectancy_pct": round(metrics["expectancy_pct"], 2),
            "avg_mae_pct": round(metrics["avg_mae"], 2),
            "avg_mfe_pct": round(metrics["avg_mfe"], 2),
            "avg_loss_mfe_pct": round(metrics["avg_loss_mfe"], 2),
            "dominant_close_reason": metrics["dominant_close_reason"],
            "dominant_exit_profile": metrics["dominant_exit_profile"],
            "dominant_stop_loss_type": metrics["dominant_stop_loss_type"],
            "dominant_stop_loss_interval": metrics["dominant_stop_loss_interval"],
            "dominant_take_profit_type": metrics["dominant_take_profit_type"],
            "dominant_take_profit_interval": metrics["dominant_take_profit_interval"],
        }
        metadata.update(extra)
        return metadata

    MISTAKE_TYPE = "regime_contradiction"
    NON_TRENDING_REGIMES = ("NEUTRAL", "SIDEWAYS", "RANGING")
    MISTAKE_CHOP_ADX = 20.0
    MISTAKE_CHOPPINESS = 62.0
    CONTINUATION_ASSUMPTIONS = frozenset((
        "expected breakout continuation",
        "expected trend or momentum follow-through",
    ))

    def is_non_trending_regime(self, meta: dict[str, Any]) -> bool:

        return is_non_trending_regime_values(
            meta.get("market_regime", ""),
            meta.get("adx_at_entry"),
            meta.get("choppiness_at_entry"),
        )

    def claims_continuation(self, meta: dict[str, Any]) -> bool:

        return self.derive_ai_assumption([meta]) in self.CONTINUATION_ASSUMPTIONS

    def classify_ai_mistake(self, meta: dict[str, Any]) -> str:

        if not self.is_non_trending_regime(meta):
            return ""
        if self.claims_continuation(meta):
            return self.MISTAKE_TYPE
        confidence = str(meta.get("entry_confidence") or meta.get("confidence") or "").upper()
        return self.MISTAKE_TYPE if confidence == "HIGH" else ""

    @staticmethod
    def derive_ai_assumption(metas: list[dict[str, Any]]) -> str:

        joined_reasoning = " ".join(
            str(meta.get("reasoning") or meta.get("ai_reasoning") or "") for meta in metas
        ).lower()
        if any(token in joined_reasoning for token in ("breakout", "break out", "breakdown", "break down")):
            return "expected breakout continuation"
        if any(
            token in joined_reasoning
            for token in ("reversal", "mean reversion", "mean-reversion", "bounce")
        ):
            return "expected reversal follow-through"
        if any(token in joined_reasoning for token in ("trend", "momentum", "continuation")):
            return "expected trend or momentum follow-through"
        if any(token in joined_reasoning for token in ("support", "resistance")):
            return "expected support/resistance reaction"
        return "AI confidence exceeded realised market follow-through"

    def derive_ai_mistake_reason(
        self,
        mistake_metas: list[dict[str, Any]],
        failed_assumption: str,
    ) -> str:

        reasons: list[str] = []
        non_trending_count = sum(1 for meta in mistake_metas if self.is_non_trending_regime(meta))
        avg_adx = self.average_meta(mistake_metas, "adx_at_entry")
        if non_trending_count:
            adx_text = f" (avg ADX {avg_adx:.0f})" if avg_adx > 0 else ""
            reasons.append(
                f"the entry snapshot was non-trending on {non_trending_count} flagged trade(s){adx_text}"
            )
        reasons.append(f"entry thesis: {failed_assumption}")
        return "; ".join(reasons)

    def derive_ai_mistake_adjustment(
        self,
        mistake_metas: list[dict[str, Any]],
    ) -> str:

        suggestions: list[str] = []
        if any(self.is_non_trending_regime(meta) for meta in mistake_metas):
            suggestions.append(
                "downgrade confidence in neutral/low-ADX markets and HOLD unless expansion volume or ADX >= 20 confirms follow-through"
            )
        if any(
            str(meta.get("entry_confidence") or meta.get("confidence") or "").upper() == "HIGH"
            for meta in mistake_metas
        ):
            suggestions.append("cap confidence one level lower until the missing confirmation is present")
        stop_type = self.exit_profiles.dominant_exit_execution_context(mistake_metas).stop_loss_type
        if stop_type == "hard":
            suggestions.append("with hard SL, reduce size or place invalidation beyond structure because chop can force exits")
        elif stop_type == "soft":
            suggestions.append("with soft SL, require a clear invalidation rule and shorter monitoring interval in chop")
        if not suggestions:
            suggestions.append("require stronger confirmation before repeating this AI reasoning pattern")
        return "; ".join(suggestions)

    def compute_group_metrics(self, group_metas: list[dict[str, Any]]) -> dict[str, Any]:

        wins = [meta for meta in group_metas if meta.get("outcome") == "WIN"]
        losses = [meta for meta in group_metas if meta.get("outcome") == "LOSS"]
        total = len(group_metas)
        win_count = len(wins)
        loss_count = len(losses)
        win_rate = win_count / total if total > 0 else 0.0
        loss_rate = loss_count / total if total > 0 else 0.0
        all_pnls = [self.as_float(meta.get("pnl_pct"), 0.0) for meta in group_metas]
        win_pnls = [self.as_float(meta.get("pnl_pct"), 0.0) for meta in wins]
        loss_pnls = [self.as_float(meta.get("pnl_pct"), 0.0) for meta in losses]
        avg_pnl = sum(all_pnls) / total if total > 0 else 0.0
        avg_win_pct = sum(win_pnls) / win_count if win_count > 0 else 0.0
        avg_loss_pct = sum(loss_pnls) / loss_count if loss_count > 0 else 0.0
        gross_profit = sum(pnl for pnl in all_pnls if pnl > 0)
        gross_loss = abs(sum(pnl for pnl in all_pnls if pnl < 0))
        if gross_loss > 0:
            profit_factor = gross_profit / gross_loss
        elif gross_profit > 0:
            profit_factor = 999.0
        else:
            profit_factor = 1.0
        expectancy_pct = win_rate * avg_win_pct + loss_rate * avg_loss_pct
        avg_mae = self.average_meta(losses, "max_drawdown_pct", absolute=True, non_zero=True)
        avg_mfe = self.average_meta(wins, "max_profit_pct", positive_only=True)
        avg_loss_mfe = self.average_meta(losses, "max_profit_pct", positive_only=True)
        loss_reasons = Counter(self.normalize_close_reason(meta.get("close_reason", "unknown")) for meta in losses)
        dominant_close_reason = loss_reasons.most_common(1)[0][0] if loss_reasons else "unknown"
        profile_metas = losses if losses else group_metas
        dominant_exit_context = self.exit_profiles.dominant_exit_execution_context(profile_metas)
        dominant_stop_loss_type = dominant_exit_context.stop_loss_type
        dominant_stop_loss_interval = dominant_exit_context.stop_loss_check_interval
        dominant_take_profit_type = dominant_exit_context.take_profit_type
        dominant_take_profit_interval = dominant_exit_context.take_profit_check_interval
        dominant_exit_profile = self.exit_profiles.format_exit_profile_from_context(dominant_exit_context)
        return {
            "total": total,
            "wins": win_count,
            "losses": loss_count,
            "win_rate": win_rate,
            "loss_rate": loss_rate,
            "avg_pnl": avg_pnl,
            "avg_win_pct": avg_win_pct,
            "avg_loss_pct": avg_loss_pct,
            "profit_factor": profit_factor,
            "expectancy_pct": expectancy_pct,
            "avg_mae": avg_mae,
            "avg_mfe": avg_mfe,
            "avg_loss_mfe": avg_loss_mfe,
            "dominant_close_reason": dominant_close_reason,
            "dominant_exit_profile": dominant_exit_profile,
            "dominant_stop_loss_type": dominant_stop_loss_type,
            "dominant_stop_loss_interval": dominant_stop_loss_interval,
            "dominant_take_profit_type": dominant_take_profit_type,
            "dominant_take_profit_interval": dominant_take_profit_interval,
            "loss_metas": losses,
        }

    SIGNIFICANCE_ALPHA = 0.05
    EVIDENCE_METHOD = "fisher_exact_one_sided"

    @staticmethod
    def fisher_exact_greater(
        group_wins: int,
        group_losses: int,
        rest_wins: int,
        rest_losses: int,
    ) -> float:

        group_total = group_wins + group_losses
        total_wins = group_wins + rest_wins
        total_losses = group_losses + rest_losses
        total = total_wins + total_losses
        if group_total <= 0 or total <= 0 or group_total > total:
            return 1.0
        denominator = math.comb(total, group_total)
        upper = min(total_wins, group_total)
        numerator = sum(
            math.comb(total_wins, wins) * math.comb(total_losses, group_total - wins)
            for wins in range(group_wins, upper + 1)
        )
        return min(1.0, max(0.0, numerator / denominator))

    @staticmethod
    def binomial_tail(trials: int, at_least: int, probability: float) -> float:

        if trials <= 0 or at_least > trials:
            return 0.0
        if at_least <= 0:
            return 1.0
        if not 0.0 < probability < 1.0:
            return 1.0 if probability <= 0.0 else 0.0
        tail = sum(
            math.comb(trials, hits) * probability**hits * (1.0 - probability) ** (trials - hits)
            for hits in range(at_least, trials + 1)
        )
        return min(1.0, max(0.0, tail))

    @staticmethod
    def is_significantly_worse(
        wins: int,
        losses: int,
        baseline_win_rate: float,
        alpha: float = SIGNIFICANCE_ALPHA,
    ) -> bool:

        total = wins + losses
        if total <= 0 or not 0.0 < baseline_win_rate < 1.0:
            return False
        tail = TradePatternAnalyzer.binomial_tail(
            total, total - wins, 1.0 - baseline_win_rate
        )
        return tail < alpha

    @staticmethod
    def holm_bonferroni_alpha(
        p_values: list[float],
        alpha: float = SIGNIFICANCE_ALPHA,
    ) -> list[float | None]:

        thresholds: list[float | None] = [None] * len(p_values)
        total = len(p_values)
        rejecting = True
        for rank, index in enumerate(sorted(range(total), key=lambda position: p_values[position])):
            if not rejecting:
                break
            threshold = alpha / (total - rank)
            if p_values[index] <= threshold:
                thresholds[index] = threshold
            else:
                rejecting = False
        return thresholds

    def derive_failure_reason(self, metrics: dict[str, Any]) -> str:

        losses = metrics["loss_metas"]
        if not losses:
            return ""
        reasons: list[str] = []
        dominant_reason = metrics["dominant_close_reason"]
        diagnostics = self.compute_loss_diagnostics(losses)
        avg_adx = diagnostics["avg_adx"]
        avg_rr = diagnostics["avg_rr"]
        avg_loss_mfe = diagnostics["avg_loss_mfe"]
        if self.is_stop_loss_reason(dominant_reason) and avg_adx > 0 and avg_adx < 20:
            reasons.append(
                f"low-ADX ({avg_adx:.0f}) choppy conditions caused {metrics['dominant_stop_loss_type']} stop-loss exits"
            )
        elif self.is_stop_loss_reason(dominant_reason):
            reasons.append(f"stop-loss hit on {metrics['losses']} of {metrics['total']} trades")
        if self.is_stop_loss_reason(dominant_reason) and metrics["dominant_stop_loss_type"] != "unknown":
            reasons.append(f"{metrics['dominant_stop_loss_type']} stop-loss execution was active")
        if avg_rr > 0 and avg_rr < 1.5:
            reasons.append(f"low average R/R ({avg_rr:.1f}) insufficient to offset losses")
        if avg_loss_mfe > 0.5:
            reasons.append(f"losers reached avg MFE +{avg_loss_mfe:.1f}% before reversing")
        if not reasons:
            reasons.append(f"exits via {dominant_reason}")
        return "; ".join(reasons)

    def derive_recommended_adjustment(self, metrics: dict[str, Any]) -> str:

        losses = metrics["loss_metas"]
        if not losses:
            return ""
        suggestions: list[str] = []
        diagnostics = self.compute_loss_diagnostics(losses)
        avg_adx = diagnostics["avg_adx"]
        avg_rr = diagnostics["avg_rr"]
        if avg_adx > 0 and avg_adx < 20:
            suggestions.append("require ADX >= 20 before entry to avoid choppy markets")
        if avg_rr > 0 and avg_rr < 1.5:
            suggestions.append("require R/R >= 1.5 for this setup type")
        dominant_reason = metrics["dominant_close_reason"]
        stop_type = metrics["dominant_stop_loss_type"]
        if self.is_stop_loss_reason(dominant_reason) and stop_type == "hard" and avg_adx > 0 and avg_adx < 20:
            suggestions.append("avoid hard-stop entries in low-ADX chop unless breakout confirmation is present")
        elif self.is_stop_loss_reason(dominant_reason) and stop_type == "hard":
            suggestions.append("for hard SL setups, reduce position size or place invalidation beyond structure")
        elif self.is_stop_loss_reason(dominant_reason) and stop_type == "soft":
            suggestions.append("for soft SL setups, define the invalidation trigger and monitor it on the configured interval")
        if diagnostics["avg_loss_mfe"] > 0.0:
            avg_loss_mfe = diagnostics["avg_loss_mfe"]
            if avg_loss_mfe > 0.5:
                suggestions.append(
                    f"move SL to breakeven after +{avg_loss_mfe * 0.5:.1f}% gain to protect against reversals"
                )
        if diagnostics["mixed_alignment_ratio"] > 0.5:
            suggestions.append("reduce position size or HOLD when timeframes are MIXED or DIVERGENT")
        if not suggestions:
            win_rate_pct = round(metrics["win_rate"] * 100)
            suggestions.append(
                f"require stronger signal confirmation (current win rate {win_rate_pct}%)"
            )
        return "; ".join(suggestions)


def adx_bucket_for_value(adx: Any) -> str:

    try:
        value = float(adx)
    except (TypeError, ValueError):
        return ""
    if not math.isfinite(value) or value <= 0:
        return ""
    if value >= 25:
        return "HIGH_ADX"
    if value < 20:
        return "LOW_ADX"
    return "MED_ADX"


def is_non_trending_regime_values(regime: Any, adx: Any, choppiness: Any) -> bool:

    try:
        adx_value = float(adx)
    except (TypeError, ValueError):
        adx_value = 0.0
    try:
        choppiness_value = float(choppiness)
    except (TypeError, ValueError):
        choppiness_value = 0.0
    return (
        str(regime or "").upper() in TradePatternAnalyzer.NON_TRENDING_REGIMES
        or 0 < adx_value < TradePatternAnalyzer.MISTAKE_CHOP_ADX
        or choppiness_value > TradePatternAnalyzer.MISTAKE_CHOPPINESS
    )


def normalized_rule_condition(value: Any) -> str:

    return str(value or "").strip().upper()


def rule_condition_matches(meta: dict[str, Any], key: str, current: Any) -> bool | None:

    declared = normalized_rule_condition(meta.get(key))
    if not declared:
        return None
    if declared == "UNKNOWN":
        return False
    current_value = normalized_rule_condition(current)
    if not current_value or current_value == "UNKNOWN":
        return False
    return declared == current_value


def rule_conditions_known(meta: dict[str, Any]) -> bool:

    if normalized_rule_condition(meta.get("rule_type")) == "STOP_POLICY":
        return (
            all(
                normalized_rule_condition(meta.get(key)) not in ("", "UNKNOWN")
                for key in ("direction", "regime", "adx_bucket", "volatility_level")
            )
            and _positive_timeframe_minutes(meta.get("source_timeframe_minutes")) > 0
        )
    return all(
        normalized_rule_condition(meta.get(key)) != "UNKNOWN"
        for key in ("direction", "regime", "adx_bucket", "entry_confidence", "exit_profile_key")
    )


def _positive_timeframe_minutes(value: Any) -> int:
    try:
        minutes = int(value)
    except (TypeError, ValueError):
        return 0
    return max(0, minutes)


def rule_scope_matches(
    meta: dict[str, Any],
    trend_direction: str,
    adx_bucket: str,
    exit_profile_key: str | None = None,
    *,
    volatility_level: str | None = None,
    timeframe_minutes: int | None = None,
) -> bool | None:

    matches = [
        rule_condition_matches(meta, "regime", trend_direction),
        rule_condition_matches(meta, "adx_bucket", adx_bucket),
    ]
    if exit_profile_key is not None:
        matches.append(rule_condition_matches(meta, "exit_profile_key", exit_profile_key))
    if volatility_level is not None:
        matches.append(rule_condition_matches(meta, "volatility_level", volatility_level))
    if timeframe_minutes is not None:
        matches.append(rule_condition_matches(meta, "source_timeframe_minutes", timeframe_minutes))
    if any(match is False for match in matches):
        return False
    if any(match is True for match in matches):
        return True
    return None


def rule_matches_trade_conditions(
    meta: dict[str, Any],
    *,
    direction: Any,
    regime: Any,
    adx_bucket: Any,
    entry_confidence: Any,
    adx: Any = 0.0,
    choppiness: Any = None,
    exit_profile_key: str | None = None,
    volatility_level: Any = None,
    timeframe_minutes: Any = None,
) -> bool:

    rule_type = str(meta.get("rule_type") or "best_practice")
    direction_match = rule_condition_matches(meta, "direction", direction)
    scope_match = rule_scope_matches(
        meta,
        regime,
        adx_bucket,
        exit_profile_key,
        volatility_level=volatility_level,
        timeframe_minutes=timeframe_minutes,
    )
    if rule_type == "anti_pattern":
        return direction_match is True and scope_match is True
    if direction_match is False or scope_match is False:
        return False
    confidence_match = rule_condition_matches(meta, "entry_confidence", entry_confidence)
    if rule_type == "ai_mistake":
        if confidence_match is not True:
            return False
        return is_non_trending_regime_values(regime, adx, choppiness)
    return confidence_match is not False


def rule_evidence_supported(meta: dict[str, Any]) -> bool:

    if str(meta.get("rule_type") or "best_practice") != "best_practice":
        return True
    if str(meta.get("evidence_method") or "") != TradePatternAnalyzer.EVIDENCE_METHOD:
        return False
    p_value = meta.get("evidence_p_value")
    alpha = meta.get("evidence_alpha")
    expectancy = meta.get("expectancy_pct")
    if p_value is None or alpha is None or expectancy is None:
        return False
    try:
        p_number = float(p_value)
        alpha_number = float(alpha)
        expectancy_number = float(expectancy)
    except (TypeError, ValueError):
        return False
    if not all(math.isfinite(number) for number in (p_number, alpha_number, expectancy_number)):
        return False
    return (
        0.0 <= p_number <= 1.0
        and alpha_number > 0.0
        and p_number <= alpha_number
        and expectancy_number > 0.0
    )
