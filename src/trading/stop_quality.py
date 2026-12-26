

import math
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from .brain_patterns import TradePatternAnalyzer, normalized_rule_condition


@dataclass(frozen=True, slots=True)
class StopWidthBucket:
    label: str
    lower: float
    upper: float
    trades: int = 0
    wins: int = 0
    losses: int = 0
    avg_pnl_pct: float = 0.0
    stop_exits: int = 0
    fast_stops: int = 0
    timed_stops: int = 0
    recovered_stops: int = 0
    stop_audits: int = 0
    wider_survived: int = 0
    fast_threshold_minutes: int = 0


@dataclass(frozen=True, slots=True)
class StopContext:
    timeframe_minutes: int
    direction: str
    regime: str
    volatility: str
    adx_bucket: str

    @property
    def key(self) -> str:
        return "|".join((
            str(self.timeframe_minutes),
            self.direction,
            self.regime,
            self.volatility,
            self.adx_bucket,
        ))

    @property
    def label(self) -> str:
        return (
            f"{self.timeframe_minutes}m / {self.direction} / {self.regime} / "
            f"{self.volatility} vol / {self.adx_bucket}"
        )


class StopQualityAnalyzer:
    BUCKETS = (
        (0.0, 1.25, "<1.25 ATR"),
        (1.25, 1.5, "1.25-1.5 ATR"),
        (1.5, 5.0, ">=1.5 ATR"),
    )
    MIN_BUCKET_TRADES = 3
    MIN_TOTAL_TRADES = 6
    MIN_TP_AUDITED_TRADES = 5
    MAX_SL_ATR_MULTIPLE = 5.0
    WILSON_Z = 1.96
    WEAK_EVIDENCE_BELOW = 10
    STRONG_EVIDENCE_FROM = 20

    def __init__(self, pattern_analyzer: TradePatternAnalyzer):
        self.pattern_analyzer = pattern_analyzer

    def build_rules(
        self, metas: list[dict[str, Any]], timeframe_minutes: int
    ) -> list[dict[str, Any]]:
        groups: dict[StopContext, list[dict[str, Any]]] = {}
        for meta in metas:
            if not isinstance(meta, dict):
                continue
            context = self._context_for(meta, timeframe_minutes)
            if context is None or self._eligible_multiple(meta) is None:
                continue
            groups.setdefault(context, []).append(meta)
        plans: list[dict[str, Any]] = []
        for context in sorted(groups, key=lambda item: item.key):
            plan = self._build_plan(context, groups[context])
            if plan is not None:
                plans.append(plan)
        return plans

    def _build_plan(
        self, context: StopContext, metas: list[dict[str, Any]]
    ) -> dict[str, Any] | None:
        rows_by_label = self._bucket_rows(metas)
        buckets = self._build_buckets(rows_by_label, context.timeframe_minutes)
        populated = [bucket for bucket in buckets if bucket.trades >= self.MIN_BUCKET_TRADES]
        sl_total = sum(bucket.trades for bucket in populated)
        sl_ok = len(populated) >= 2 and sl_total >= self.MIN_TOTAL_TRADES
        tp_audited, tp_overshoot, tp_metas = self._tp_overshoot(metas)
        tp_ok = tp_audited >= self.MIN_TP_AUDITED_TRADES
        if not sl_ok and not tp_ok:
            return None
        populated_labels = {bucket.label for bucket in populated}
        sl_rows = [
            meta for label in populated_labels for _multiple, meta in rows_by_label[label]
        ]
        primary = sl_rows if sl_ok else tp_metas
        contributing = [*sl_rows, *tp_metas] if tp_ok else sl_rows
        support = len(primary)
        pnl_values = [self._float(meta.get("pnl_pct")) for meta in primary]
        wins = sum(1 for value in pnl_values if value > 0)
        losses = support - wins
        evidence_latest_at = self._latest_evidence_time(contributing)
        strength = self._evidence_strength(support)
        metadata: dict[str, Any] = {
            "rule_type": "stop_policy",
            "active": True,
            "source_pattern": f"STOP_WIDTH|{context.key}",
            "direction": context.direction,
            "regime": context.regime,
            "volatility_level": context.volatility,
            "adx_bucket": context.adx_bucket,
            "source_timeframe_minutes": context.timeframe_minutes,
            "support_count": support,
            "wins": wins,
            "losses": losses,
            "win_rate": round(wins / support * 100.0, 1) if support else 0.0,
            "expectancy_pct": round(sum(pnl_values) / support, 2) if support else 0.0,
            "evidence_method": "stop_width_buckets",
            "evidence_tested_at": datetime.now(UTC).isoformat(),
            "evidence_strength": strength,
            "evidence_scope": "stop_width+tp_audit" if sl_ok and tp_ok else (
                "stop_width" if sl_ok else "tp_audit"
            ),
            "stop_fast_threshold_minutes": context.timeframe_minutes,
            "stop_bucket_edges": "1.25,1.5",
            "tp_audited_trades": tp_audited,
            "tp_overshoot_trades": tp_overshoot,
        }
        if evidence_latest_at is not None:
            metadata["evidence_latest_at"] = evidence_latest_at.isoformat()
        text = f"STOP/TP WIDTH EVIDENCE (closed trades, unchanged initial stops) [{context.label}]:"
        if sl_ok:
            narrow = populated[0]
            wider = populated[1:]
            narrow_ci = self.wilson_interval(narrow.wins, narrow.trades)
            metadata["win_rate_ci_low"] = round(narrow_ci[0] * 100.0, 1)
            metadata["win_rate_ci_high"] = round(narrow_ci[1] * 100.0, 1)
            wider_trades = sum(bucket.trades for bucket in wider)
            wider_ci = self.wilson_interval(
                sum(bucket.wins for bucket in wider), wider_trades
            )
            metadata["wider_win_rate_ci_low"] = round(wider_ci[0] * 100.0, 1)
            metadata["wider_win_rate_ci_high"] = round(wider_ci[1] * 100.0, 1)
            buckets_text = "; ".join(self._bucket_text(bucket) for bucket in populated)
            summary = self._summary_text(
                populated, context.timeframe_minutes, support, strength, narrow_ci, wider_ci
            )
            text = f"{text} {buckets_text}. {summary}"
        if tp_ok:
            tp_ci = self.wilson_interval(tp_overshoot, tp_audited)
            metadata["tp_overshoot_ci_low"] = round(tp_ci[0] * 100.0, 1)
            metadata["tp_overshoot_ci_high"] = round(tp_ci[1] * 100.0, 1)
            tp_text = (
                f"Post-exit MFE exceeded the original TP distance in {tp_overshoot}/{tp_audited} "
                f"audited trades (95% CI {tp_ci[0] * 100.0:.0f}-{tp_ci[1] * 100.0:.0f}%"
            )
            tp_text += f"; evidence strength: {strength})." if not sl_ok else ")"
            if not sl_ok:
                tp_text += (
                    " Observed TP overshoot frequency only; no TP level is recommended and this is not a cap."
                )
            text = f"{text} {tp_text}"
        return {
            "rule_id": f"rule_stop_policy_{self.pattern_analyzer.exit_profiles.sanitize_rule_key(context.key)}",
            "text": text,
            "metadata": metadata,
        }

    def _context_for(
        self, meta: dict[str, Any], default_timeframe: int
    ) -> StopContext | None:
        direction = normalized_rule_condition(meta.get("direction"))
        if direction not in ("LONG", "SHORT"):
            return None
        regime = normalized_rule_condition(meta.get("market_regime"))
        if not regime or regime == "UNKNOWN":
            return None
        volatility = normalized_rule_condition(meta.get("volatility_level"))
        if not volatility or volatility == "UNKNOWN":
            return None
        adx_bucket = self.pattern_analyzer.adx_bucket_for_meta(meta)
        if not adx_bucket:
            return None
        timeframe = self._meta_timeframe(meta, default_timeframe)
        if timeframe is None:
            return None
        return StopContext(timeframe, direction, regime, volatility, adx_bucket)

    @staticmethod
    def _meta_timeframe(meta: dict[str, Any], default_timeframe: int) -> int | None:
        raw_timeframe = meta.get("timeframe_minutes")
        timeframe = 0
        if raw_timeframe is not None:
            try:
                timeframe = int(raw_timeframe)
            except (TypeError, ValueError):
                timeframe = 0
        if timeframe > 0:
            return timeframe
        try:
            default = int(default_timeframe)
        except (TypeError, ValueError):
            return None
        return default if default > 0 else None

    def _bucket_rows(
        self, metas: list[dict[str, Any]]
    ) -> dict[str, list[tuple[float, dict[str, Any]]]]:
        groups: dict[str, list[tuple[float, dict[str, Any]]]] = {
            label: [] for _lower, _upper, label in self.BUCKETS
        }
        for meta in metas:
            multiple = self._eligible_multiple(meta)
            if multiple is None or multiple <= 0 or multiple > self.MAX_SL_ATR_MULTIPLE:
                continue
            for lower, upper, label in self.BUCKETS:
                if lower <= multiple < upper:
                    groups[label].append((multiple, meta))
                    break
        return groups

    def _build_buckets(
        self,
        groups: dict[str, list[tuple[float, dict[str, Any]]]],
        timeframe_minutes: int,
    ) -> list[StopWidthBucket]:
        result = []
        for lower, upper, label in self.BUCKETS:
            rows = groups[label]
            if not rows:
                result.append(StopWidthBucket(
                    label=label,
                    lower=lower,
                    upper=upper,
                    fast_threshold_minutes=timeframe_minutes,
                ))
                continue
            pnl_values = [self._float(meta.get("pnl_pct")) for _multiple, meta in rows]
            stop_trades = [
                meta for _multiple, meta in rows
                if self.pattern_analyzer.is_stop_loss_reason(
                    meta.get("exit_reason") or meta.get("close_reason")
                )
            ]
            timed = [
                self._float(meta.get("hold_minutes")) for meta in stop_trades
                if self._finite(meta.get("hold_minutes"))
            ]
            fast = sum(1 for value in timed if value <= timeframe_minutes)
            audited = [
                meta for meta in stop_trades
                if bool(meta.get("post_exit_audit_status") == "complete")
            ]
            recovered = sum(1 for meta in audited if bool(meta.get("post_exit_tp_reached")))
            survived = sum(1 for meta in audited if bool(meta.get("post_exit_wider_stop_tp")))
            wins = sum(1 for value in pnl_values if value > 0)
            result.append(StopWidthBucket(
                label=label,
                lower=lower,
                upper=upper,
                trades=len(rows),
                wins=wins,
                losses=len(rows) - wins,
                avg_pnl_pct=sum(pnl_values) / len(pnl_values),
                stop_exits=len(stop_trades),
                fast_stops=fast,
                timed_stops=len(timed),
                recovered_stops=recovered,
                stop_audits=len(audited),
                wider_survived=survived,
                fast_threshold_minutes=timeframe_minutes,
            ))
        return result

    def _bucket_text(self, bucket: StopWidthBucket) -> str:
        low, high = self.wilson_interval(bucket.wins, bucket.trades)
        parts = [
            f"{bucket.label}: n={bucket.trades}",
            (
                f"{bucket.wins}W/{bucket.losses}L ({bucket.wins / bucket.trades * 100.0:.0f}% win, "
                f"95% CI {low * 100.0:.0f}-{high * 100.0:.0f}%)"
            ),
            f"avg P&L {bucket.avg_pnl_pct:+.2f}%",
            f"stop exits {bucket.stop_exits}/{bucket.trades}",
        ]
        if bucket.timed_stops:
            parts.append(
                f"fast stops {bucket.fast_stops}/{bucket.timed_stops} "
                f"(<= {bucket.fast_threshold_minutes} min)"
            )
        if bucket.stop_audits:
            parts.append(
                f"post-stop TP recovery {bucket.recovered_stops}/{bucket.stop_audits}, "
                f"wider-stop TP {bucket.wider_survived}/{bucket.stop_audits}"
            )
        return ", ".join(parts)

    def _summary_text(
        self,
        buckets: list[StopWidthBucket],
        timeframe_minutes: int,
        support: int,
        strength: str,
        narrow_ci: tuple[float, float],
        wider_ci: tuple[float, float],
    ) -> str:
        narrow = buckets[0]
        wider = buckets[1:]
        wider_trades = sum(bucket.trades for bucket in wider)
        wider_wins = sum(bucket.wins for bucket in wider)
        wider_stop_audits = sum(bucket.stop_audits for bucket in wider)
        wider_recovered = sum(bucket.recovered_stops for bucket in wider)
        wider_fast = sum(bucket.fast_stops for bucket in wider)
        wider_timed = sum(bucket.timed_stops for bucket in wider)
        narrow_rate = narrow.wins / narrow.trades * 100.0 if narrow.trades else 0.0
        wider_rate = wider_wins / wider_trades * 100.0 if wider_trades else 0.0
        parts = [
            (
                f"narrowest bucket {narrow.label} wins {narrow_rate:.0f}% vs wider {wider_rate:.0f}% "
                f"(95% CI {narrow_ci[0] * 100.0:.0f}-{narrow_ci[1] * 100.0:.0f}% vs "
                f"{wider_ci[0] * 100.0:.0f}-{wider_ci[1] * 100.0:.0f}%)"
            )
        ]
        if wider_stop_audits and narrow.stop_audits:
            narrow_recovery = narrow.recovered_stops / narrow.stop_audits * 100.0
            wider_recovery = wider_recovered / wider_stop_audits * 100.0
            parts.append(
                f"post-stop TP recovery {narrow_recovery:.0f}% vs {wider_recovery:.0f}%"
            )
        if wider_timed and narrow.timed_stops:
            narrow_fast = narrow.fast_stops / narrow.timed_stops * 100.0
            wider_fast_rate = wider_fast / wider_timed * 100.0
            parts.append(f"fast-stop rate {narrow_fast:.0f}% vs {wider_fast_rate:.0f}%")
        parts.append(f"evidence strength: {strength} (n={support})")
        parts.append(
            "Use this as evidence for the SL/TP decision, not as a hard floor; "
            f"fast stop means a stop exit within {timeframe_minutes} minute(s)."
        )
        return "; ".join(parts) + "."

    def _tp_overshoot(
        self, metas: list[dict[str, Any]]
    ) -> tuple[int, int, list[dict[str, Any]]]:
        audited_metas: list[dict[str, Any]] = []
        overshoot = 0
        for meta in metas:
            if self._eligible_multiple(meta) is None:
                continue
            if str(meta.get("post_exit_audit_status") or "") != "complete":
                continue
            if not all(
                self._finite(meta.get(key))
                for key in ("post_exit_mfe_r", "tp_distance_pct", "sl_distance_pct")
            ):
                continue
            risk = self._float(meta.get("sl_distance_pct"))
            target = self._float(meta.get("tp_distance_pct"))
            if risk <= 0 or target <= 0:
                continue
            audited_metas.append(meta)
            tp_r = target / risk
            if self._float(meta.get("post_exit_mfe_r")) > tp_r + 0.05:
                overshoot += 1
        return len(audited_metas), overshoot, audited_metas

    @classmethod
    def _evidence_strength(cls, sample_size: int) -> str:
        if sample_size < cls.WEAK_EVIDENCE_BELOW:
            return "weak"
        if sample_size < cls.STRONG_EVIDENCE_FROM:
            return "moderate"
        return "strong"

    @classmethod
    def wilson_interval(cls, successes: int, total: int) -> tuple[float, float]:
        if total <= 0:
            return 0.0, 0.0
        proportion = successes / total
        z = cls.WILSON_Z
        denominator = 1.0 + z * z / total
        center = (proportion + z * z / (2.0 * total)) / denominator
        margin = (
            z * math.sqrt((proportion * (1.0 - proportion) + z * z / (4.0 * total)) / total)
            / denominator
        )
        return max(0.0, center - margin), min(1.0, center + margin)

    @classmethod
    def _latest_evidence_time(cls, metas: list[dict[str, Any]]) -> datetime | None:
        times = [
            parsed for parsed in (cls._meta_evidence_time(meta) for meta in metas)
            if parsed is not None
        ]
        return max(times) if times else None

    @classmethod
    def _meta_evidence_time(cls, meta: dict[str, Any]) -> datetime | None:
        parsed = cls._parse_timestamp(meta.get("exit_timestamp"))
        if parsed is not None:
            return parsed
        epoch = meta.get("exit_epoch")
        if cls._finite(epoch):
            try:
                return datetime.fromtimestamp(cls._float(epoch), UTC)
            except (OverflowError, OSError, ValueError):
                return None
        return cls._parse_timestamp(meta.get("timestamp"))

    @staticmethod
    def _parse_timestamp(value: Any) -> datetime | None:
        if not value:
            return None
        try:
            parsed = datetime.fromisoformat(str(value))
        except (TypeError, ValueError):
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        return parsed.astimezone(UTC)

    @classmethod
    def _sl_atr_multiple(cls, meta: dict[str, Any]) -> float | None:
        explicit = meta.get("sl_atr_multiple")
        if cls._finite(explicit):
            return cls._float(explicit)
        sl_distance = meta.get("sl_distance_pct")
        atr_percentage = meta.get("atr_percentage_at_entry")
        if not cls._finite(sl_distance) or not cls._finite(atr_percentage):
            return None
        atr_value = cls._float(atr_percentage)
        if atr_value <= 0:
            return None
        return cls._float(sl_distance) * 100.0 / atr_value

    def _eligible_multiple(self, meta: dict[str, Any]) -> float | None:
        if meta.get("outcome") not in ("WIN", "LOSS"):
            return None
        modified = meta.get("stop_modified_before_exit")
        if modified is None:
            modified = bool(meta.get("profit_lock_count")) or abs(self._float(meta.get("sl_change"))) > 0
        if bool(modified):
            return None
        return self._sl_atr_multiple(meta)

    @staticmethod
    def _float(value: Any) -> float:
        try:
            return float(value)
        except (TypeError, ValueError):
            return 0.0

    @staticmethod
    def _finite(value: Any) -> bool:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return False
        return math.isfinite(number)
