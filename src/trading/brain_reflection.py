

from collections import Counter
from datetime import UTC, datetime
from typing import Any

from src.logger.logger import Logger

from .brain_exit_profiles import ExitProfileResolver
from .brain_patterns import TradePatternAnalyzer, normalized_rule_condition
from .stop_quality import StopQualityAnalyzer
from .vector_memory import VectorMemoryService


class BrainReflectionEngine:
    PATTERN_MIN_CLOSED_TRADES = 3
    LOSS_PATTERN_MIN_LOSSES = 5
    ANTI_PATTERN_MIN_LOSS_RATE = 0.6
    BASELINE_MIN_CLOSED_TRADES = 10
    AI_MISTAKE_MIN_SAMPLES = 5
    RETIRE_MIN_CONTRADICTIONS = 3

    def __init__(
        self,
        logger: Logger,
        vector_memory: VectorMemoryService,
        analyzer: TradePatternAnalyzer,
        exit_profiles: ExitProfileResolver,
    ):

        self.logger = logger
        self.vector_memory = vector_memory
        self.analyzer = analyzer
        self.exit_profiles = exit_profiles
        self.stop_quality_analyzer = StopQualityAnalyzer(analyzer)

    def retire_contradicted_rules(self) -> list[str]:

        retired: list[str] = []
        try:
            active_rules = self.vector_memory.get_active_rules(
                n_results=max(1, self.vector_memory.semantic_rule_count)
            )
            for rule in active_rules:
                metadata = rule.get("metadata", {})
                contradictions = float(metadata.get("contradiction_count") or 0)
                validations = float(metadata.get("validation_hit_count") or 0)
                support = float(metadata.get("support_count") or 0)
                if contradictions < max(self.RETIRE_MIN_CONTRADICTIONS, support / 2):
                    continue
                if contradictions <= validations:
                    continue
                reason = f"auto: {int(contradictions)} contradictions vs {int(validations)} validations"
                if self.vector_memory.deactivate_semantic_rule(rule["rule_id"], reason):
                    retired.append(rule["rule_id"])
                    self.logger.info(
                        "Retired rule %s after %s contradictions (%s validations)",
                        rule["rule_id"], int(contradictions), int(validations),
                    )
        except Exception as e:  # noqa: BLE001
            self.logger.warning("Rule retirement failed: %s", e)
        return retired

    @staticmethod
    def _closed_win_rate(metas: list[dict[str, Any]]) -> tuple[float, int]:

        closed = [meta for meta in metas if meta.get("outcome") in ("WIN", "LOSS")]
        if not closed:
            return 0.0, 0
        wins = sum(1 for meta in closed if meta.get("outcome") == "WIN")
        return wins / len(closed), len(closed)

    def trigger_reflection(self) -> None:

        try:
            all_metas = self.vector_memory.get_trade_metadatas(exclude_updates=True)
            closed_metas = [
                meta for meta in all_metas
                if isinstance(meta, dict) and meta.get("outcome") in ("WIN", "LOSS")
            ]
            win_metas = [meta for meta in closed_metas if meta.get("outcome") == "WIN"]
            baseline_win_rate, closed_count = self._closed_win_rate(closed_metas)
            baseline_usable = (
                len(win_metas) >= 5
                and closed_count >= self.BASELINE_MIN_CLOSED_TRADES
                and 0.0 < baseline_win_rate < 1.0
            )
            rule_count = self.vector_memory.semantic_rule_count
            active_rules = self.vector_memory.get_active_rules(
                n_results=max(1, rule_count)
            ) if isinstance(rule_count, int) else self.vector_memory.get_active_rules()
            existing_best_ids = {
                rule.get("rule_id")
                for rule in active_rules
                if str((rule.get("metadata") or {}).get("rule_type") or "best_practice")
                == "best_practice"
            }

            def build_win_key(meta: dict[str, Any]) -> str:
                regime = normalized_rule_condition(meta.get("market_regime"))
                direction = normalized_rule_condition(meta.get("direction"))
                adx_label = self.analyzer.adx_bucket_for_meta(meta)
                if (
                    direction not in ("LONG", "SHORT")
                    or not regime
                    or regime == "UNKNOWN"
                    or not adx_label
                ):
                    return ""
                return "|".join([
                    direction,
                    self.exit_profiles.safe_key_part(regime).upper(),
                    adx_label,
                    self.exit_profiles.build_exit_profile_key(meta),
                ])

            groups: dict[str, list[dict[str, Any]]] = {}
            for meta in closed_metas:
                key = build_win_key(meta)
                if key:
                    groups.setdefault(key, []).append(meta)
            total_wins = len(win_metas)
            total_losses = closed_count - total_wins
            evaluations: list[dict[str, Any]] = []
            for pattern_key, group_metas in groups.items():
                metrics = self.analyzer.compute_group_metrics(group_metas)
                rest_wins = total_wins - metrics["wins"]
                rest_losses = total_losses - metrics["losses"]
                rest_total = rest_wins + rest_losses
                rest_win_rate = rest_wins / rest_total if rest_total else 0.0
                p_value = self.analyzer.fisher_exact_greater(
                    metrics["wins"], metrics["losses"], rest_wins, rest_losses
                )
                surprise_values = [
                    float(m.get("surprise_ratio", 1.0))
                    for m in group_metas
                    if m.get("surprise_ratio") is not None
                ]
                avg_surprise = sum(surprise_values) / len(surprise_values) if surprise_values else 0.0
                evaluations.append({
                    "pattern_key": pattern_key,
                    "group_metas": group_metas,
                    "metrics": metrics,
                    "avg_surprise": avg_surprise,
                    "p_value": p_value,
                    "rest_total": rest_total,
                    "rest_win_rate": rest_win_rate,
                })
            family = [
                evaluation for evaluation in evaluations
                if evaluation["metrics"]["total"] >= self.PATTERN_MIN_CLOSED_TRADES
            ]
            thresholds = self.analyzer.holm_bonferroni_alpha(
                [evaluation["p_value"] for evaluation in family]
            )
            threshold_by_key = {
                evaluation["pattern_key"]: threshold
                for evaluation, threshold in zip(family, thresholds)
            }
            tested_at = datetime.now(UTC).isoformat()
            for evaluation in evaluations:
                pattern_key = evaluation["pattern_key"]
                group_metas = evaluation["group_metas"]
                metrics = evaluation["metrics"]
                win_count = metrics["wins"]
                losses = metrics["losses"]
                total = metrics["total"]
                rest_total = evaluation["rest_total"]
                rest_win_rate = evaluation["rest_win_rate"]
                p_value = evaluation["p_value"]
                threshold = threshold_by_key.get(pattern_key)
                reason = ""
                if total < self.PATTERN_MIN_CLOSED_TRADES:
                    reason = "closed sample below minimum"
                elif win_count < 3:
                    reason = "fewer than 3 wins"
                elif metrics["win_rate"] < 0.6:
                    reason = "win rate below 60%"
                elif round(metrics["expectancy_pct"], 2) <= 0:
                    reason = "expectancy not positive"
                elif not baseline_usable:
                    reason = "closed-trade baseline below minimum"
                elif threshold is None:
                    reason = "not significant after Holm correction"
                passed = not reason
                rule_id = f"rule_best_{self.exit_profiles.sanitize_rule_key(pattern_key)}"
                if not passed and rule_id not in existing_best_ids:
                    if total < self.PATTERN_MIN_CLOSED_TRADES:
                        self.logger.debug(
                            "Pattern %s rejected: only %s closed trades (need %s+)",
                            pattern_key, total, self.PATTERN_MIN_CLOSED_TRADES,
                        )
                    elif win_count < 3:
                        self.logger.debug(
                            "Pattern %s rejected: only %s win occurrences (need 3+)", pattern_key, win_count
                        )
                    elif metrics["win_rate"] < 0.6:
                        self.logger.debug(
                            "Pattern %s rejected: win rate %s < 60%% (%s/%s trades)",
                            pattern_key, f"{metrics['win_rate']:.0%}", win_count, total,
                        )
                    elif round(metrics["expectancy_pct"], 2) <= 0:
                        self.logger.debug(
                            "Pattern %s rejected: expectancy %.2f%% per trade is not positive",
                            pattern_key, metrics["expectancy_pct"],
                        )
                    elif not baseline_usable:
                        self.logger.debug(
                            "Best-practice reflection skipped for %s: baseline needs %s+ closed trades, 5+ wins "
                            "and a rate inside (0, 1), got %s closed at %.0f%%",
                            pattern_key, self.BASELINE_MIN_CLOSED_TRADES, closed_count,
                            baseline_win_rate * 100,
                        )
                    else:
                        self.logger.debug(
                            "Pattern %s rejected: p=%.4f is not significant against the %.0f%% "
                            "win rate on the other %s trades after Holm correction",
                            pattern_key, p_value, rest_win_rate * 100, rest_total,
                        )
                    continue
                sample_meta = group_metas[0]
                direction = normalized_rule_condition(sample_meta.get("direction"))
                regime = normalized_rule_condition(sample_meta.get("market_regime"))
                adx_bucket = self.analyzer.adx_bucket_for_meta(sample_meta)
                adx_level = self.analyzer.adx_level_from_bucket(adx_bucket)
                exit_profile = metrics["dominant_exit_profile"]
                stats_text = (
                    f"{win_count} wins, {losses} losses — {metrics['win_rate']:.0%} win rate vs "
                    f"{rest_win_rate:.0%} on the other {rest_total} trades, n={total}, "
                    f"expectancy {metrics['expectancy_pct']:+.2f}%/trade"
                )
                if passed:
                    assert threshold is not None
                    rule_text = (
                        f"{direction} trades perform well in {regime} market with {adx_level}. "
                        f"Exit profile: {exit_profile}. ({stats_text}, p={p_value:.4f}, "
                        f"Holm threshold {threshold:.4f}"
                    )
                else:
                    rule_text = (
                        f"{direction} trades in {regime} market with {adx_level} are not confirmed as best practice "
                        f"({reason}). Exit profile: {exit_profile}. ({stats_text}, p={p_value:.4f}"
                    )
                avg_surprise = evaluation["avg_surprise"]
                if avg_surprise > 0:
                    flag = " ⚠️ high surprise" if avg_surprise > 1.5 else ""
                    rule_text += f", avg surprise: {avg_surprise:.2f}{flag}"
                rule_text += ")"
                stored = self.vector_memory.store_semantic_rule(
                    rule_id=rule_id,
                    rule_text=rule_text,
                    metadata=self.analyzer.build_rule_metadata(
                        "best_practice",
                        pattern_key,
                        metrics,
                        total_analyzed=total_wins,
                        direction=direction,
                        regime=regime,
                        adx_bucket=adx_bucket,
                        exit_profile_key=self.exit_profiles.build_exit_profile_key(sample_meta),
                        evidence_method=self.analyzer.EVIDENCE_METHOD,
                        evidence_baseline_win_rate=round(rest_win_rate * 100, 1),
                        evidence_p_value=p_value,
                        evidence_alpha=threshold if passed else 0.0,
                        evidence_tested_at=tested_at,
                    ),
                )
                if passed:
                    self.logger.info("Reflection complete: stored best-practice rule '%s'", rule_text)
                elif stored:
                    self.logger.info("Reflection retired rule evidence for %s: %s", rule_id, reason)
        except Exception as e:  # noqa: BLE001
            self.logger.warning("Reflection failed: %s", e)

    def trigger_loss_reflection(self) -> None:

        try:
            all_metas = self.vector_memory.get_trade_metadatas(exclude_updates=True)
            loss_metas = [meta for meta in all_metas if meta.get("outcome") == "LOSS"]
            if len(loss_metas) < self.LOSS_PATTERN_MIN_LOSSES:
                self.logger.debug(
                    "Not enough losing trades for anti-pattern reflection (need %s+)",
                    self.LOSS_PATTERN_MIN_LOSSES,
                )
                return

            def build_loss_key(meta: dict[str, Any]) -> str:
                direction = normalized_rule_condition(meta.get("direction"))
                regime = normalized_rule_condition(meta.get("market_regime"))
                if (
                    direction not in ("LONG", "SHORT")
                    or not regime
                    or regime == "UNKNOWN"
                ):
                    return ""
                return "|".join([
                    direction,
                    self.exit_profiles.safe_key_part(regime).upper(),
                ])

            pattern_counts = Counter(
                key for key in (build_loss_key(meta) for meta in loss_metas) if key
            )
            if not pattern_counts:
                return
            active_rule_ids = {
                str(rule.get("rule_id") or "")
                for rule in self.vector_memory.get_active_rules(n_results=None)
            }
            baseline_win_rate, closed_count = self._closed_win_rate(all_metas)
            for pattern_key, loss_count in pattern_counts.most_common():
                if loss_count < self.LOSS_PATTERN_MIN_LOSSES:
                    self.logger.debug(
                        "Anti-pattern %s rejected: only %s occurrences (need %s+)",
                        pattern_key,
                        loss_count,
                        self.LOSS_PATTERN_MIN_LOSSES,
                    )
                    continue
                group_metas = [meta for meta in all_metas if build_loss_key(meta) == pattern_key]
                metrics = self.analyzer.compute_group_metrics(group_metas)
                if (
                    metrics["loss_rate"] < self.ANTI_PATTERN_MIN_LOSS_RATE
                    and metrics["win_rate"] >= baseline_win_rate
                ):
                    self.logger.debug(
                        "Anti-pattern %s rejected: %s losses in %s trades is not below the %.0f%% baseline",
                        pattern_key,
                        metrics["losses"],
                        metrics["total"],
                        baseline_win_rate * 100,
                    )
                    continue
                significant = closed_count >= self.BASELINE_MIN_CLOSED_TRADES and (
                    self.analyzer.is_significantly_worse(
                        metrics["wins"], metrics["losses"], baseline_win_rate
                    )
                )
                rule_type = (
                    "anti_pattern"
                    if significant and metrics["loss_rate"] >= self.ANTI_PATTERN_MIN_LOSS_RATE
                    else "corrective"
                )
                surprise_values = [
                    float(m.get("surprise_ratio", 1.0))
                    for m in group_metas
                    if m.get("surprise_ratio") is not None
                ]
                avg_surprise = sum(surprise_values) / len(surprise_values) if surprise_values else 0.0
                failure_reason = self.analyzer.derive_failure_reason(metrics)
                recommended_adjustment = self.analyzer.derive_recommended_adjustment(metrics)
                sample_meta = group_metas[0] if group_metas else {}
                direction = normalized_rule_condition(sample_meta.get("direction"))
                regime = normalized_rule_condition(sample_meta.get("market_regime"))
                close_reason = metrics["dominant_close_reason"]
                exit_profile = metrics["dominant_exit_profile"]
                type_label = "⚠️ AVOID" if rule_type == "anti_pattern" else "⚡ IMPROVE"
                rule_text = (
                    f"{type_label}: {direction} trades in {regime} market exit most often via {close_reason} "
                    f"({metrics['losses']} losses, {metrics['wins']} wins — {metrics['win_rate']:.0%} win rate "
                    f"vs {baseline_win_rate:.0%} baseline, n={metrics['total']}"
                )
                if avg_surprise > 0:
                    rule_text += f", avg surprise: {avg_surprise:.2f}"
                rule_text += f"). Exit profile: {exit_profile}."
                rule_id = f"rule_{rule_type}_{self.exit_profiles.sanitize_rule_key(pattern_key)}"
                stored = self.vector_memory.store_semantic_rule(
                    rule_id=rule_id,
                    rule_text=rule_text,
                    metadata=self.analyzer.build_rule_metadata(
                        rule_type,
                        pattern_key,
                        metrics,
                        source_loss_count=loss_count,
                        failure_reason=failure_reason,
                        recommended_adjustment=recommended_adjustment,
                        direction=direction,
                        regime=regime,
                        baseline_win_rate=round(baseline_win_rate * 100, 1),
                    ),
                )
                other_type = "corrective" if rule_type == "anti_pattern" else "anti_pattern"
                other_id = f"rule_{other_type}_{self.exit_profiles.sanitize_rule_key(pattern_key)}"
                if (
                    stored
                    and other_id in active_rule_ids
                    and self.vector_memory.deactivate_semantic_rule(
                        other_id, f"auto: superseded by {rule_id}"
                    )
                ):
                    active_rule_ids.discard(other_id)
                    self.logger.info(
                        "Retired superseded loss rule %s after storing %s", other_id, rule_id
                    )
                self.logger.info(
                    "Loss reflection complete: stored %s rule '%s'", rule_type, rule_id
                )
        except Exception as e:  # noqa: BLE001
            self.logger.warning("Loss reflection failed: %s", e)

    def trigger_stop_reflection(self) -> None:

        try:
            metas = self.vector_memory.get_trade_metadatas(exclude_updates=True)
            plans = self.stop_quality_analyzer.build_rules(
                metas, self.vector_memory.timeframe_minutes
            )
            active_stop_rules = [
                rule for rule in self.vector_memory.get_active_rules(n_results=None)
                if str((rule.get("metadata") or {}).get("rule_type") or "") == "stop_policy"
            ]
            planned_ids = {plan["rule_id"] for plan in plans}
            for rule in active_stop_rules:
                rule_id = str(rule.get("rule_id") or "")
                if not rule_id or rule_id in planned_ids:
                    continue
                if self.vector_memory.deactivate_semantic_rule(
                    rule_id, "auto: insufficient current stop/TP evidence"
                ):
                    self.logger.info(
                        "Stop/TP rule retired: %s (insufficient current evidence)", rule_id
                    )
            existing = {
                str(rule.get("rule_id") or ""): rule for rule in active_stop_rules
            }
            for plan in plans:
                rule = existing.get(plan["rule_id"])
                if rule is not None and self._same_stop_plan(rule, plan):
                    continue
                stored = self.vector_memory.store_semantic_rule(
                    plan["rule_id"], plan["text"], plan["metadata"]
                )
                if stored:
                    self.logger.info(
                        "Stop/TP reflection complete: stored rule '%s'", plan["rule_id"]
                    )
        except Exception as e:  # noqa: BLE001
            self.logger.warning("Stop/TP reflection failed: %s", e)

    @staticmethod
    def _same_stop_plan(rule: dict[str, Any], plan: dict[str, Any]) -> bool:
        if str(rule.get("text") or "") != str(plan.get("text") or ""):
            return False
        metadata = rule.get("metadata") or {}
        return all(
            metadata.get(key) == value
            for key, value in (plan.get("metadata") or {}).items()
            if key != "evidence_tested_at"
        )

    def trigger_ai_mistake_reflection(self) -> None:

        try:
            all_metas = self.vector_memory.get_trade_metadatas(exclude_updates=True)
            mistake_metas = [meta for meta in all_metas if self.analyzer.classify_ai_mistake(meta)]
            if len(mistake_metas) < self.AI_MISTAKE_MIN_SAMPLES:
                self.logger.debug(
                    "Not enough AI mistake samples for reflection (need %s+)",
                    self.AI_MISTAKE_MIN_SAMPLES,
                )
                return

            def build_mistake_key(meta: dict[str, Any]) -> str:
                mistake_type = self.analyzer.classify_ai_mistake(meta)
                confidence = normalized_rule_condition(
                    meta.get("entry_confidence") or meta.get("confidence")
                )
                if not mistake_type or confidence not in ("HIGH", "MEDIUM", "LOW"):
                    return ""
                return "|".join([
                    self.exit_profiles.safe_key_part(mistake_type).upper(),
                    self.exit_profiles.safe_key_part(confidence).upper(),
                ])

            complement_metas = [
                meta for meta in all_metas
                if meta.get("outcome") in ("WIN", "LOSS") and not self.analyzer.classify_ai_mistake(meta)
            ]
            if not complement_metas:
                self.logger.debug("AI mistake reflection skipped: every closed trade carries the flag")
                return
            baseline_win_rate, closed_count = self._closed_win_rate(complement_metas)
            complement_loss_rate = (
                sum(1 for meta in complement_metas if meta.get("outcome") == "LOSS") / len(complement_metas)
            )
            pattern_counts = Counter(
                key for key in (build_mistake_key(meta) for meta in mistake_metas) if key
            )
            for pattern_key, mistake_count in pattern_counts.most_common():
                if mistake_count < self.AI_MISTAKE_MIN_SAMPLES:
                    self.logger.debug(
                        "AI mistake pattern %s rejected: only %s occurrence(s) (need %s+)",
                        pattern_key, mistake_count, self.AI_MISTAKE_MIN_SAMPLES,
                    )
                    continue
                matched_mistakes = [meta for meta in mistake_metas if build_mistake_key(meta) == pattern_key]
                metrics = self.analyzer.compute_group_metrics(matched_mistakes)
                if metrics["loss_rate"] <= complement_loss_rate:
                    self.logger.debug(
                        "AI mistake pattern %s rejected: loss rate %s does not exceed the %s of unflagged trades",
                        pattern_key, f"{metrics['loss_rate']:.0%}", f"{complement_loss_rate:.0%}",
                    )
                    continue
                if closed_count < self.BASELINE_MIN_CLOSED_TRADES or not self.analyzer.is_significantly_worse(
                    metrics["wins"], metrics["losses"], baseline_win_rate
                ):
                    self.logger.debug(
                        "AI mistake pattern %s rejected: %s losses in %s flagged trades is not significantly worse than the %.0f%% baseline",
                        pattern_key, metrics["losses"], metrics["total"], baseline_win_rate * 100,
                    )
                    continue
                sample_meta = matched_mistakes[0]
                mistake_type = self.analyzer.classify_ai_mistake(sample_meta)
                confidence = normalized_rule_condition(
                    sample_meta.get("entry_confidence") or sample_meta.get("confidence")
                )
                surprise_values = [
                    float(m.get("surprise_ratio", 1.0))
                    for m in matched_mistakes
                    if m.get("surprise_ratio") is not None
                ]
                avg_surprise = sum(surprise_values) / len(surprise_values) if surprise_values else 0.0
                failed_assumption = self.analyzer.derive_ai_assumption(matched_mistakes)
                failure_reason = self.analyzer.derive_ai_mistake_reason(matched_mistakes, failed_assumption)
                recommended_adjustment = self.analyzer.derive_ai_mistake_adjustment(matched_mistakes)
                rule_text = (
                    f"🧠 AI MISTAKE: {confidence} confidence entries ({failed_assumption}) ran into a non-trending regime. "
                    f"Exit profile: {metrics['dominant_exit_profile']}. "
                    f"({mistake_count} flagged: {metrics['wins']}W/{metrics['losses']}L — "
                    f"{metrics['win_rate']:.0%} win rate vs {baseline_win_rate:.0%} on the other "
                    f"{closed_count} trades, avg P&L {metrics['avg_pnl']:+.2f}%"
                )
                if avg_surprise > 0:
                    rule_text += f", avg surprise: {avg_surprise:.2f}"
                rule_text += ")"
                rule_id = f"rule_ai_mistake_{self.exit_profiles.sanitize_rule_key(pattern_key)}"
                self.vector_memory.store_semantic_rule(
                    rule_id=rule_id,
                    rule_text=rule_text,
                    metadata=self.analyzer.build_rule_metadata(
                        "ai_mistake",
                        pattern_key,
                        metrics,
                        source_mistake_count=mistake_count,
                        mistake_type=mistake_type,
                        entry_confidence=str(confidence).upper(),
                        failed_assumption=failed_assumption,
                        failure_reason=failure_reason,
                        recommended_adjustment=recommended_adjustment,
                        baseline_win_rate=round(baseline_win_rate * 100, 1),
                        complement_trades=closed_count,
                    ),
                )
                self.logger.info("AI mistake reflection complete: stored rule '%s'", rule_id)
        except Exception as e:  # noqa: BLE001
            self.logger.warning("AI mistake reflection failed: %s", e)
