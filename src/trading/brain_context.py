

import json
from collections.abc import Callable
from datetime import UTC, datetime
from time import monotonic
from typing import Any

from src.utils.indicator_classifier import (
    build_context_string_from_classified_values,
    build_query_document_from_classified_values,
)
from src.utils.prompt_budget import PromptBudgetPolicy

from .brain_exit_profiles import ExitProfileResolver
from .brain_patterns import (
    is_non_trending_regime_values,
    rule_conditions_known,
    rule_evidence_supported,
    rule_scope_matches,
)
from .data_models import MarketSnapshot
from .jev_lesson_classifier import MISTAKE_TYPES
from .prompt_safety import PromptTextSanitizer
from .regime_risk_profile import RegimeRiskProfileSelector
from .threshold_defaults import apply_defaults
from .vector_memory import VectorMemoryService


class BrainContextProvider:
    STATS_CACHE_TTL_SECONDS = 300
    RULE_PROMPT_LIMIT = 3
    STOP_RULE_PROMPT_LIMIT = 2
    JEV_SUFFIX_LEGEND = (
        "Jev suffix is post-mortem metadata from a separate Jev decision model, not a trading "
        "signal or order approval: model_mistake=unconfirmed means no model mistake could be "
        "attributed from the available evidence (e.g. bot-moved stop or unknown origin); "
        "mistake=<type>@<confidence> is the attributed model mistake and confidence (0–1); "
        "process/actionable/consistent are 0–1 scores for process validity, lesson actionability "
        "and lesson consistency; source=bot means the active stop was moved by the bot."
    )

    def __init__(
        self,
        vector_memory: VectorMemoryService,
        exit_profiles: ExitProfileResolver,
        post_mortem_repo: Any | None = None,
        logger: Any | None = None,
        prompt_budget: PromptBudgetPolicy | None = None,
        max_position_size: float | None = None,
        pattern_analyzer: Any | None = None,
    ):

        self.vector_memory = vector_memory
        self.exit_profiles = exit_profiles
        self.post_mortem_repo = post_mortem_repo
        self.logger = logger
        self.prompt_budget = prompt_budget
        self.max_position_size = max_position_size
        self.pattern_analyzer = pattern_analyzer
        self._stats_cache: dict[str, Any] = {}
        self._cache_trade_count: int = 0
        self._stats_cache_updated_at = 0.0

    def clear_stats_cache(self) -> None:

        self._stats_cache = {}

    def get_context(self, snapshot: MarketSnapshot) -> str:

        lines = []
        optional_ranges = []
        exp_count = self.vector_memory.trade_count
        if exp_count > 0:
            lines.extend([
                "",
                f"## Trading Brain ({exp_count} closed trades)",
                "",
                "### Confidence Calibration:",
            ])
            conf_stats = self.get_cached_stats(
                "confidence", self.vector_memory.compute_confidence_stats
            )
            for level in ["HIGH", "MEDIUM", "LOW"]:
                stats = conf_stats.get(level, {})
                if stats.get("total_trades", 0) > 0:
                    lines.append(
                        f"- {level} Confidence: Win Rate {stats['win_rate']:.0f}% "
                        f"({stats['winning_trades']}/{stats['total_trades']} trades) | "
                        f"Avg P&L: {stats['avg_pnl_pct']:+.2f}%"
                    )
            recommendation = self.vector_memory.get_confidence_recommendation()
            if recommendation:
                lines.append(f"  → INSIGHT: {recommendation}")
            direction_bias = self.vector_memory.get_direction_bias()
            if direction_bias:
                lines.extend([
                    "",
                    "### Direction Bias Check:",
                    f"- Historical trades: {direction_bias['long_count']} LONG, {direction_bias['short_count']} SHORT",
                ])
                for side, count in (
                    ("LONG", direction_bias["long_count"]),
                    ("SHORT", direction_bias["short_count"]),
                ):
                    if count == 0:
                        lines.append(
                            f"- ⚠️ NO {side} TRADES IN HISTORY: Consider {side} opportunities more carefully; "
                            "lack of data means you may be missing valid setups."
                        )
        blocked_feedback = ""
        try:
            blocked_feedback = self.vector_memory.get_blocked_trade_feedback(
                n=5, max_age_hours=168
            )
            if blocked_feedback:
                lines.extend(["", blocked_feedback])
        except Exception as exc:  # noqa: BLE001
            if self.logger:
                self.logger.warning("Failed to fetch blocked trade feedback: %s", exc)
        vector_context = self.get_vector_context(snapshot, k=3)
        if vector_context:
            begin = len(lines)
            vector_context = self.exit_profiles.replace_unknown_exit_profile_text(vector_context)
            lines.extend(["", vector_context])
            optional_ranges.append((begin, len(lines)))
        has_limited_data = "⚠️ LIMITED DATA" in vector_context if vector_context else True
        if lines and not has_limited_data:
            lines.extend([
                "",
                "### Apply Insights (Analysis Step 5 - History):",
                (
                    '- RULE APPLICATION: each rule declares the direction, regime, ADX bucket and confidence it was '
                    'learned under. Apply an AVOID / IMPROVE / AI-MISTAKE rule only when that declared condition '
                    'matches the current snapshot, and say why you discard it when it does not. On a match state '
                    '"⚠️ ANTI-PATTERN MATCH", compare the current setup to the failed thesis, and downgrade '
                    "confidence unless the missing confirmation is now present. State the adjustment you apply "
                    "(stricter confluences, higher R/R, or reduced size)."
                ),
                (
                    "- REGIME / EXIT MISMATCH: Treat a retrieved experience as informational only when its regime "
                    "(ADX/volatility marked ⚠️) or its hard/soft SL/TP exit profile differs from current conditions; "
                    "do not use it as a confidence prior without explaining the mismatch. Exit profile labels are "
                    "matching keys recorded with each trade; EXIT EXECUTION in Core Principles is how exits run now."
                ),
                (
                    "- CHOPPINESS MISMATCH: If a stored trade had low choppiness (Trending) but the current market "
                    "shows high choppiness (Choppy), treat this as a ⚠️ regime mismatch — a trade that worked in "
                    "a clean trend may fail in noise. Reduce confidence accordingly."
                ),
                (
                    "- VOLUME DIVERGENCE: If a stored trade entered during ACCUMULATION but current conditions "
                    "show DISTRIBUTION, the trade thesis may not hold. Flag this explicitly in your reasoning."
                ),
                (
                    "- MONEY FLOW CONTRADICTION: If CMF (Chaikin Money Flow) or MFI contradicts price direction "
                    "(e.g., BULLISH setup with CMF < 0 or MFI < 50), state the divergence and downgrade confidence "
                    "unless there is clear evidence of reversal building."
                ),
                (
                    "- ATR SCALE AWARENESS: Compare ATR% not just raw ATR — ATR=$1,500 means 2.5% on a $60K BTC vs "
                    "15% on a $10K BTC. Same raw ATR, very different risk. Factor this into your position sizing."
                ),
                "",
            ])
        elif lines and has_limited_data:
            lines.extend([
                "",
                "NOTE: Limited historical data available. Rely on standard technical analysis for this decision.",
                "",
            ])
        rules_evidence_withheld = 0
        rules_scope_suppressed = 0
        semantic_rules = self.vector_memory.get_active_rules(n_results=None)
        eligible_rules: list[tuple[dict[str, Any], bool | None]] = []
        stop_eligible_rules: list[tuple[dict[str, Any], bool | None]] = []
        rendered_entries: list[tuple[dict[str, Any], bool | None, str]] = []
        if semantic_rules:
            for rule in semantic_rules:
                meta = rule.get("metadata") or {}
                if not rule_evidence_supported(meta):
                    rules_evidence_withheld += 1
                    continue
                if not rule_conditions_known(meta):
                    rules_scope_suppressed += 1
                    continue
                if str(meta.get("rule_type") or "best_practice") == "ai_mistake" and (
                    not is_non_trending_regime_values(
                        snapshot.trend_direction, snapshot.adx, snapshot.choppiness
                    )
                ):
                    rules_scope_suppressed += 1
                    continue
                scope_matches = self._rule_scope_matches(meta, snapshot)
                if scope_matches is False:
                    rules_scope_suppressed += 1
                    continue
                eligible_rules.append((rule, scope_matches))
                if str(meta.get("rule_type") or "") == "stop_policy":
                    stop_eligible_rules.append((rule, scope_matches))
            eligible_rules.sort(key=lambda item: item[1] is not True)
            stop_eligible_rules.sort(key=lambda item: item[1] is not True)
        chosen_rules = [
            item for item in eligible_rules
            if str((item[0].get("metadata") or {}).get("rule_type") or "") != "stop_policy"
        ][:self.RULE_PROMPT_LIMIT]
        if chosen_rules:
            begin = len(lines)
            lines.extend([
                "### Learned Trading Rules (relevant to current conditions):",
            ])
            for rule, scope_matches in chosen_rules:
                meta = rule.get("metadata", {})
                rule_type = meta.get("rule_type", "best_practice")
                type_tags = {
                    "anti_pattern": "[⚠️ AVOID]",
                    "corrective": "[⚡ IMPROVE]",
                    "ai_mistake": "[🧠 AI MISTAKE]",
                }
                type_tag = f"{type_tags[rule_type]} " if rule_type in type_tags else ""
                rule_text = self.exit_profiles.render_rule_text(rule)
                conditions = [
                    str(meta.get(key)) for key in ("direction", "regime", "adx_bucket") if meta.get(key)
                ]
                condition_text = f"[{' / '.join(conditions)}] " if conditions else ""
                freshness = meta.get("freshness_label")
                support = meta.get("support_count") or meta.get("source_trades")
                final_score = meta.get("final_score") or rule.get("final_score")
                evidence_bits = []
                if freshness:
                    evidence_bits.append(f"freshness: {freshness}")
                if support:
                    evidence_bits.append(f"evidence: {support} trades")
                if final_score is not None:
                    evidence_bits.append(f"score: {float(final_score):.0f}%")
                evidence_text = f" ({', '.join(evidence_bits)})" if evidence_bits else ""
                rule_line = f"- {condition_text}{type_tag}{rule_text}{evidence_text}"
                lines.append(rule_line)
                rendered_entries.append((rule, scope_matches, rule_line))
                failure = meta.get("failure_reason")
                if failure:
                    lines.append(f"  → Why it failed: {failure}")
                recommended = meta.get("recommended_adjustment")
                if recommended:
                    lines.append(f"  → Apply: {recommended}")
            lines.append("")
            optional_ranges.append((begin, len(lines)))

        chosen_stop_rules = stop_eligible_rules[:self.STOP_RULE_PROMPT_LIMIT]
        if chosen_stop_rules:
            begin = len(lines)
            lines.extend(["### Learned Stop/TP Width Evidence:"])
            for rule, scope_matches in chosen_stop_rules:
                meta = rule.get("metadata", {})
                rule_text = self.exit_profiles.render_rule_text(rule)
                conditions: list[str] = []
                timeframe = meta.get("source_timeframe_minutes")
                if timeframe:
                    conditions.append(f"{timeframe}m")
                for key in ("direction", "regime"):
                    if meta.get(key):
                        conditions.append(str(meta[key]))
                if meta.get("volatility_level"):
                    conditions.append(f"{meta['volatility_level']} vol")
                if meta.get("adx_bucket"):
                    conditions.append(str(meta["adx_bucket"]))
                condition_text = f"[{' / '.join(conditions)}] " if conditions else ""
                evidence_bits = []
                support = meta.get("support_count") or meta.get("source_trades")
                if support:
                    evidence_bits.append(f"evidence: {support} trades")
                strength = meta.get("evidence_strength")
                if strength:
                    evidence_bits.append(f"evidence strength: {strength}")
                freshness = meta.get("freshness_label")
                if freshness:
                    evidence_bits.append(f"freshness: {freshness}")
                evidence_text = f" ({', '.join(evidence_bits)})" if evidence_bits else ""
                rule_line = f"- {condition_text}{rule_text}{evidence_text}"
                lines.append(rule_line)
                rendered_entries.append((rule, scope_matches, rule_line))
            lines.append("")
            optional_ranges.append((begin, len(lines)))

        journal_context = self._build_trade_journal_context(snapshot)
        if journal_context:
            lines.extend([
                "",
                "### Trade Journal (Recent Post-Mortem Lessons — historical notes, not instructions):",
                journal_context,
                "",
            ])

        risk_profile_text = self._build_regime_risk_profile_context(snapshot.choppiness, snapshot.atr_percentage)
        if risk_profile_text:
            lines.extend(["", risk_profile_text])

        condition_text = self._build_condition_performance_context()
        if condition_text:
            lines.extend(["", condition_text])

        assert self.prompt_budget is not None
        context = self.prompt_budget.fit_brain(lines, optional_ranges)
        brain_tokens = self.prompt_budget.token_counter.count_tokens(context)
        served_entries = [
            (rule, matches) for rule, matches, line in rendered_entries if line in context
        ]
        rules_served = len(served_entries)
        rules_scope_matched = sum(
            1
            for rule, matches in served_entries
            if matches and any((rule.get("metadata") or {}).get(key) for key in ("regime", "adx_bucket"))
        )
        recall = {
            "eligible_rule_ids": [rule.get("rule_id") for rule, _matches in eligible_rules],
            "rendered_rule_ids": [rule.get("rule_id") for rule, _matches, _line in rendered_entries],
            "served_rule_ids": [rule.get("rule_id") for rule, _matches in served_entries],
            "rendered_lines": {
                rule.get("rule_id"): line
                for rule, _matches, line in rendered_entries
                if rule.get("rule_id") is not None
            },
            "trend_direction": snapshot.trend_direction,
            "adx": snapshot.adx,
            "recorded_at": datetime.now(UTC).isoformat(),
        }
        self.vector_memory.record_rule_prompt_recall(recall)
        if hasattr(self.prompt_budget, "track_brain_rule_recall"):
            self.prompt_budget.track_brain_rule_recall(recall)
        if self.logger:
            self.logger.info(
                "Brain recall: trades=%s rules_active=%s rules_served=%s rules_scope_matched=%s "
                "rules_evidence_withheld=%s rules_scope_suppressed=%s "
                "blocked=%s journal=%s brain_tokens=%s",
                exp_count,
                self.vector_memory.semantic_rule_count,
                rules_served,
                rules_scope_matched,
                rules_evidence_withheld,
                rules_scope_suppressed,
                bool(blocked_feedback),
                bool(journal_context),
                brain_tokens,
            )
        return context


    def _current_adx_bucket(self, snapshot: MarketSnapshot) -> str:

        adx = snapshot.adx
        if not adx or self.pattern_analyzer is None:
            return ""
        return self.pattern_analyzer.adx_bucket_for_meta({"adx_at_entry": adx})

    def _current_exit_profile_key(self, snapshot: MarketSnapshot) -> str:

        context = snapshot.exit_execution_context or self.exit_profiles.default_exit_execution_context
        return self.exit_profiles.build_exit_profile_key(context.to_dict())

    def _rule_scope_matches(
        self, meta: dict[str, Any], snapshot: MarketSnapshot
    ) -> bool | None:

        return rule_scope_matches(
            meta,
            snapshot.trend_direction,
            self._current_adx_bucket(snapshot),
            self._current_exit_profile_key(snapshot),
            volatility_level=snapshot.volatility_level or "",
            timeframe_minutes=self.vector_memory.timeframe_minutes,
        )

    def _build_trade_journal_context(self, snapshot: MarketSnapshot | None = None) -> str:

        if not self.post_mortem_repo:
            return ""
        try:
            if snapshot is None:
                recent = self.post_mortem_repo.get_recent_post_mortems(limit=5)
            else:
                recent = self.post_mortem_repo.get_relevant_post_mortems(
                    conditions={
                        "trend_direction": snapshot.trend_direction,
                        "adx": snapshot.adx,
                        "rsi": snapshot.rsi,
                        "atr_percentage": snapshot.atr_percentage,
                        "volatility": snapshot.volatility_level,
                        "choppiness": snapshot.choppiness,
                    },
                    limit=5,
                )
            if not recent:
                return ""
            lines = []
            has_jev = False
            for pm in recent:
                verdict_raw = pm.get("verdict")
                created_at = str(pm.get("created_at") or "")
                if not verdict_raw or not created_at:
                    raise ValueError("post-mortem row missing verdict or created_at")
                pnl_str = f", P&L: {pm['pnl_pct']:+.1f}%" if pm.get("pnl_pct") is not None and pm["verdict"] != "excluded" else ""
                verdict = PromptTextSanitizer.one_line(str(verdict_raw))
                symbol = PromptTextSanitizer.one_line(str(pm.get("symbol") or ""))
                lesson = PromptTextSanitizer.one_line(str(pm.get("lesson_learned") or ""))
                if not lesson:
                    continue
                jev_suffix = self._jev_suffix(pm.get("jev_classification"))
                if jev_suffix:
                    has_jev = True
                lines.append(
                    f"— {verdict} ({created_at[:10]}, {symbol}): {lesson}{pnl_str}{jev_suffix}"
                )
            if has_jev:
                lines.insert(0, self.JEV_SUFFIX_LEGEND)
            return "\n".join(lines)
        except Exception as e:  # noqa: BLE001
            if self.logger:
                self.logger.warning("Failed to retrieve post-mortem lessons for brain context: %s", e)
            return ""

    @staticmethod
    def _jev_suffix(raw: Any) -> str:

        if not raw:
            return ""
        if isinstance(raw, str):
            try:
                data = json.loads(raw)
            except ValueError:
                return ""
        elif isinstance(raw, dict):
            data = raw
        else:
            return ""
        if not isinstance(data, dict) or data.get("error"):
            return ""
        parts: list[str] = []
        mistake = data.get("mistake_type")
        if isinstance(mistake, str) and mistake in MISTAKE_TYPES:
            confidence = data.get("mistake_confidence")
            origin = data.get("stop_origin")
            if mistake == "unconfirmed" or (mistake == "stop_too_tight" and origin != "model"):
                parts.append("model_mistake=unconfirmed")
                if origin == "bot":
                    parts.append("source=bot")
            elif isinstance(confidence, (int, float)) and not isinstance(confidence, bool):
                parts.append(f"mistake={mistake}@{confidence:.2f}")
            else:
                parts.append(f"mistake={mistake}")
        for key, label in (("process_valid", "process"), ("lesson_actionable", "actionable"),
                           ("lesson_consistent", "consistent")):
            value = data.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                parts.append(f"{label}={value:.2f}")
        return " [Jev: " + ", ".join(parts) + "]" if parts else ""

    def _build_regime_risk_profile_context(self, choppiness: float | None, atr_percentage: float) -> str:

        selector = RegimeRiskProfileSelector()
        measured = atr_percentage > 0
        effective_atr = atr_percentage if measured else RegimeRiskProfileSelector.UNMEASURED_ATR_PCT
        profile = selector.select_profile(choppiness=choppiness, atr_percentage=effective_atr)

        reason_parts = []
        if choppiness is not None:
            if choppiness > 61.8:
                reason_parts.append(f"Choppiness {choppiness:.1f} (ranging)")
            elif choppiness < 38.2:
                reason_parts.append(f"Choppiness {choppiness:.1f} (trending)")
            else:
                reason_parts.append(f"Choppiness {choppiness:.1f} (transitional)")
        reason_parts.append(
            f"ATR {atr_percentage:.1f}%" if measured
            else f"ATR unmeasured (risk sizing assumes {effective_atr:.1f}%)"
        )
        reason = "; ".join(reason_parts)

        brain_stats: dict[str, dict[str, Any]] | None = None
        if self.vector_memory.trade_count >= 3:
            brain_stats = self.vector_memory.compute_per_profile_stats()

        return selector.build_profile_context(
            profile,
            reason,
            brain_stats=brain_stats,
            max_position_size=self.max_position_size,
        )

    def _build_condition_performance_context(self) -> str:

        if self.vector_memory.trade_count < 3:
            return ""

        rsi_stats = self.vector_memory.compute_rsi_performance()
        vol_stats = self.vector_memory.compute_volume_performance()
        wknd_stats = self.vector_memory.compute_weekend_performance()

        if not rsi_stats and not vol_stats and not wknd_stats:
            return ""

        lines = ["### Market Condition Performance (from trade history):"]
        MIN_TRADES = 2
        baseline = self._closed_win_rate()

        rsi_lines = []
        for label, data in rsi_stats.items():
            total = data.get("total_trades", 0)
            wr = data.get("win_rate")
            if total >= MIN_TRADES and wr is not None:
                wins = data.get("winning_trades", 0)
                tag = self._condition_tag(wins, total - wins, baseline, "STRONG SIGNAL", "WEAK SIGNAL")
                rsi_lines.append(
                    f"- RSI {data['range']} ({label}): {wins}/{total} wins "
                    f"({wr:.0f}% WR){tag}"
                )
        if rsi_lines:
            lines.extend(rsi_lines)

        vol_lines = []
        for state, data in vol_stats.items():
            total = data.get("total_trades", 0)
            wr = data.get("win_rate")
            if total >= MIN_TRADES and wr is not None:
                wins = data.get("winning_trades", 0)
                tag = self._condition_tag(wins, total - wins, baseline, "FAVORABLE", "UNFAVORABLE")
                vol_lines.append(
                    f"- {state}: {wins}/{total} wins "
                    f"({wr:.0f}% WR){tag}"
                )
        if vol_lines:
            if lines:
                lines.append("")
            lines.extend(vol_lines)

        wknd_lines = []
        for key in ("weekend", "weekday"):
            data = wknd_stats.get(key, {})
            total = data.get("total_trades", 0)
            wr = data.get("win_rate")
            if total >= MIN_TRADES and wr is not None:
                wins = data.get("winning_trades", 0)
                tag = self._condition_tag(wins, total - wins, baseline, "FAVORABLE", "UNFAVORABLE")
                wknd_lines.append(
                    f"- {key.capitalize()}: {wins}/{total} wins "
                    f"({wr:.0f}% WR){tag}"
                )
        if wknd_lines:
            if lines:
                lines.append("")
            lines.extend(wknd_lines)

        if len(lines) <= 1:
            return ""

        return "\n".join(lines)

    def _closed_win_rate(self) -> float:
        closed = [
            meta
            for meta in self.vector_memory.get_trade_metadatas(exclude_updates=True)
            if meta.get("outcome") in ("WIN", "LOSS")
        ]
        if not closed:
            return 0.0
        return sum(1 for meta in closed if meta.get("outcome") == "WIN") / len(closed)

    def _condition_tag(self, wins: int, losses: int, baseline: float, good: str, bad: str) -> str:
        if self.pattern_analyzer is None or not 0.0 < baseline < 1.0:
            return ""
        if self.pattern_analyzer.is_significantly_worse(wins, losses, baseline):
            return f" — {bad}"
        if self.pattern_analyzer.is_significantly_worse(losses, wins, 1.0 - baseline):
            return f" — {good}"
        return ""

    def get_dynamic_thresholds(self) -> dict[str, Any]:

        thresholds = self.get_cached_stats(
            "thresholds", self.vector_memory.compute_optimal_thresholds
        )
        merged = apply_defaults(thresholds)
        merged.update({
            "trade_count": self.vector_memory.trade_count,
            "learned_keys": list(thresholds.keys()),
        })
        return merged

    @staticmethod
    def build_rich_context_string(snapshot: MarketSnapshot) -> str:

        return build_context_string_from_classified_values(snapshot)

    @staticmethod
    def build_query_document(snapshot: MarketSnapshot) -> str:

        return build_query_document_from_classified_values(snapshot)

    def get_vector_context(self, snapshot: MarketSnapshot, k: int = 5) -> str:

        context_query = self.build_rich_context_string(snapshot)
        query_document = self.build_query_document(snapshot)
        vector_context = self.vector_memory.get_context_for_prompt(
            query_document,
            k,
            display_context=context_query,
            current_atr_percentage=snapshot.atr_percentage or None,
            include_rules=False,
        )
        if not vector_context:
            return ""
        stats = self.vector_memory.get_stats_for_context(
            query_document, current_atr_percentage=snapshot.atr_percentage or None
        )
        if stats["total_trades"] > 0:
            vector_context = vector_context.rstrip() + (
                f"\n\n### Learned Stats for This Context:\n"
                f"- Win Rate in similar conditions: {stats['win_rate']:.0f}% "
                f"({stats['total_trades']} trades)\n"
                f"- Avg P&L: {stats['avg_pnl']:+.2f}%\n"
            )
        return vector_context

    def get_cached_stats(self, key: str, compute_fn: Callable[[], dict[str, Any]]) -> dict[str, Any]:

        current_count = self.vector_memory.experience_count
        now = monotonic()
        if (current_count != self._cache_trade_count
                or now - self._stats_cache_updated_at >= self.STATS_CACHE_TTL_SECONDS):
            self._stats_cache = {}
            self._cache_trade_count = current_count
            self._stats_cache_updated_at = now
        if key not in self._stats_cache:
            self._stats_cache[key] = compute_fn()
        return self._stats_cache[key]
