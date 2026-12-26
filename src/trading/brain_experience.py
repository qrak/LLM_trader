

import math
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from src.logger.logger import Logger
from src.utils.indicator_classifier import (
    build_context_string_from_classified_values,
    build_exit_execution_context_from_position,
)

from .brain_patterns import TradePatternAnalyzer
from .data_models import (
    ExitExecutionContext,
    MarketConditions,
    MarketSnapshot,
    Position,
    TradeDecision,
)
from .stop_loss_tightening_policy import TighteningEvaluation
from .vector_memory import VectorMemoryService

PAPER_EXIT_REASON_SOURCES = {
    "analysis_signal": "model",
    "stop_loss": "policy",
    "take_profit": "policy",
    "time_decay": "policy",
}


class BrainExperienceRecorder:
    def __init__(
        self,
        logger: Logger,
        vector_memory: VectorMemoryService,
        pattern_analyzer: TradePatternAnalyzer,
        default_exit_execution_context: ExitExecutionContext,
    ):

        self.logger = logger
        self.vector_memory = vector_memory
        self.pattern_analyzer = pattern_analyzer
        self.default_exit_execution_context = default_exit_execution_context

    @staticmethod
    def dedup_id(position: Position) -> str:

        return f"trade_{position.entry_time.isoformat()}"

    @staticmethod
    def _timeframe_bucket(tf_minutes: int | None) -> str:

        if tf_minutes is None or tf_minutes <= 0:
            return "unknown"
        if tf_minutes < 60:
            return "scalping"
        if tf_minutes < 240:
            return "intraday"
        if tf_minutes < 1440:
            return "swing"
        return "position"

    @classmethod
    def _timeframe_metadata(cls, timeframe_minutes: int | None) -> dict[str, Any]:

        if timeframe_minutes is None:
            return {}
        try:
            minutes = int(timeframe_minutes)
        except (TypeError, ValueError):
            return {}
        if minutes <= 0:
            return {}
        return {
            "timeframe_minutes": minutes,
            "timeframe_bucket": cls._timeframe_bucket(minutes),
        }

    def record_closed_trade(
        self,
        position: Position,
        close_price: float,
        close_reason: str,
        market_conditions: MarketConditions,
        entry_decision: TradeDecision | None = None,
        timeframe_minutes: int | None = None,
        pnl_pct: float | None = None,
        pnl_details: dict[str, Any] | None = None,
        evidence: Any | None = None,
        exit_timestamp: datetime | None = None,
    ) -> float | None:

        if pnl_details is None:
            pnl_details = position.realized_pnl(close_price)
        if pnl_pct is not None:
            net_pnl = float(pnl_pct)
        else:
            net_pnl = float(pnl_details["pnl_net_pct"])
        is_win = net_pnl > 0
        expected_pnl_pct = position.tp_distance_pct * 100
        surprise_ratio = round(
            abs(net_pnl - expected_pnl_pct) / max(abs(expected_pnl_pct), 0.01), 4
        )
        conditions = market_conditions
        exit_execution_context = build_exit_execution_context_from_position(position).with_defaults(
            self.default_exit_execution_context
        )
        entry_confidence = entry_decision.confidence if entry_decision else position.confidence
        entry_action = entry_decision.action if entry_decision else position.direction
        reasoning = entry_decision.reasoning if entry_decision else "N/A"
        condition_str = build_context_string_from_classified_values(
            MarketSnapshot.from_conditions(conditions, exit_execution_context)
        )
        trade_id = self.dedup_id(position)
        position_id = f"{position.symbol}|{position.entry_time.isoformat()}"
        entry_price = position.entry_price
        vwap_distance_pct = (
            (entry_price - conditions.vwap) / entry_price if conditions.vwap > 0 else None
        )
        chandelier_distance_pct = (
            (entry_price - conditions.chandelier_long) / entry_price
            if conditions.chandelier_long > 0
            else None
        )
        stored = self.vector_memory.store_experience(
            trade_id=trade_id,
            market_context=condition_str,
            outcome="WIN" if is_win else "LOSS",
            pnl_pct=net_pnl,
            direction=position.direction,
            confidence=entry_confidence,
            reasoning=reasoning,
            symbol=position.symbol,
            close_reason=close_reason,
            metadata={
                "entry_action": entry_action,
                "entry_confidence": entry_confidence,
                "ai_reasoning": reasoning if reasoning != "N/A" else "",
                "adx_at_entry": position.adx_at_entry,
                "rsi_at_entry": position.rsi_at_entry,
                "atr_at_entry": position.atr_at_entry,
                "atr_percentage_at_entry": conditions.atr_percentage,
                "volatility_level": position.volatility_level,
                "sl_distance_pct": position.sl_distance_pct,
                "tp_distance_pct": position.tp_distance_pct,
                "surprise_ratio": surprise_ratio,
                "rr_ratio": position.rr_ratio_at_entry,
                "max_drawdown_pct": position.max_drawdown_pct,
                "max_profit_pct": position.max_profit_pct,
                "fear_greed_index": conditions.fear_greed_index,
                "market_regime": conditions.trend_direction,
                "trend_direction_at_entry": position.trend_direction_at_entry,
                "trend_strength": conditions.trend_strength,
                "is_weekend": conditions.is_weekend,
                "position_size_pct": position.size_pct,
                **self._timeframe_metadata(timeframe_minutes),
                "timeframe_alignment": conditions.timeframe_alignment,
                "market_sentiment": conditions.market_sentiment,
                "order_book_bias": conditions.order_book_bias,
                "macd_signal": conditions.macd_signal,
                "bb_pos": conditions.bb_position,
                "choppiness_at_entry": conditions.choppiness,
                "rsi_level": conditions.rsi_level,
                "volume_state": conditions.volume_state,
                "vwap_at_entry": conditions.vwap,
                "vwap_distance_pct": vwap_distance_pct,
                "chandelier_distance_pct": chandelier_distance_pct,
                "mfi_at_entry": conditions.mfi,
                "cmf_at_entry": conditions.cmf,
                "bb_percent_b": conditions.bb_percent_b,
                "chandelier_long": conditions.chandelier_long,
                "pfe_at_entry": conditions.pfe,
                "supertrend_signal": conditions.supertrend_direction,
                "portfolio_pnl_pct": conditions.portfolio_pnl_pct,
                "regime_profile": position.regime_profile,
                "position_entry_timestamp": position.entry_time.isoformat(),
                "position_entry_trade_id": trade_id,
                "position_id": position_id,
                **exit_execution_context.to_dict(),
                **self.pattern_analyzer.extract_factor_scores(position.confluence_factors),
                **self._attribution_metadata(position, close_reason, evidence, pnl_details),
                **self._stop_quality_metadata(position, exit_timestamp),
            }
        )
        if not stored:
            self.logger.warning(
                "Experience for %s was not stored — no rule feedback and no brain update",
                position.symbol,
            )
            return None
        adx_bucket = (
            self.pattern_analyzer.adx_bucket_for_meta({"adx_at_entry": position.adx_at_entry})
            if position.adx_at_entry
            else None
        )
        self.vector_memory.update_rule_validation_feedback(
            conditions={
                "direction": position.direction,
                "regime": conditions.trend_direction,
                "adx_bucket": adx_bucket,
                "entry_confidence": entry_confidence,
                "adx": position.adx_at_entry,
                "choppiness": conditions.choppiness,
                "exit_profile_key": self.pattern_analyzer.exit_profiles.build_exit_profile_key(
                    exit_execution_context.to_dict()
                ),
            },
            outcome="WIN" if is_win else "LOSS",
            event_id=trade_id,
        )
        self.logger.info(
            "Updated brain from %s trade (%s, P&L: %s%%)",
            position.direction,
            close_reason,
            f"{net_pnl:+.2f}",
        )
        return net_pnl

    @staticmethod
    def _evidence_source(evidence: Any) -> str:
        if isinstance(evidence, dict):
            raw = evidence.get("source")
        else:
            raw = getattr(evidence, "source", None)
        return str(raw) if raw is not None else ""

    @classmethod
    def _exit_source(cls, position: Position, evidence: Any, close_reason: str) -> str:
        explicit = str(position.exit_source or "").strip().lower()
        if explicit and explicit != "unknown":
            return explicit
        reason = str(close_reason or "").strip()
        if cls._evidence_source(evidence) == "paper_simulation":
            return PAPER_EXIT_REASON_SOURCES.get(reason.lower(), "unknown")
        if reason.startswith(("Executor confirmed flat", "CLOSE signal")):
            return "executor"
        if "exit trigger:" in reason:
            return "policy"
        return "unknown"

    @classmethod
    def _attribution_metadata(
        cls,
        position: Position,
        close_reason: str,
        evidence: Any,
        pnl_details: dict[str, Any],
    ) -> dict[str, Any]:
        meta: dict[str, Any] = {
            "policy_version": position.policy_version,
            "entry_source": position.entry_source,
            "sl_source": position.sl_source,
            "tp_source": position.tp_source,
            "exit_source": cls._exit_source(position, evidence, close_reason),
            "exit_reason": position.exit_reason or close_reason,
            "effective_sl": position.stop_loss,
            "effective_tp": position.take_profit,
        }
        if position.shadow_rule_id:
            meta["shadow_rule_id"] = position.shadow_rule_id
        if position.initial_stop_loss is not None:
            meta["original_sl"] = position.initial_stop_loss
            meta["sl_change"] = position.stop_loss - position.initial_stop_loss
        if position.initial_take_profit is not None:
            meta["original_tp"] = position.initial_take_profit
        events = [event for event in position.profit_lock_events if isinstance(event, dict)]
        if events:
            latest = events[-1]
            for source_key, meta_key in (
                ("tier", "profit_lock_tier"),
                ("fraction", "profit_lock_fraction"),
                ("old_sl", "profit_lock_sl_from"),
                ("new_sl", "profit_lock_sl_to"),
                ("sl_change", "profit_lock_sl_change"),
                ("r_multiple", "profit_lock_r_multiple"),
                ("peak_profit_pct", "profit_lock_peak_profit_pct"),
            ):
                value = latest.get(source_key)
                if value is not None:
                    meta[meta_key] = value
            meta["profit_lock_count"] = len(events)
        risk_fraction = position.sl_distance_pct
        risk_pct = None
        if (
            isinstance(risk_fraction, (int, float))
            and not isinstance(risk_fraction, bool)
            and math.isfinite(risk_fraction)
            and risk_fraction > 0
        ):
            risk_pct = float(risk_fraction) * 100.0
        net_pct = pnl_details.get("pnl_net_pct")
        if risk_pct is not None:
            if position.max_profit_pct > 0:
                meta["mfe_r"] = position.max_profit_pct / risk_pct
            if position.max_drawdown_pct < 0:
                meta["mae_r"] = position.max_drawdown_pct / risk_pct
            if isinstance(net_pct, (int, float)) and not isinstance(net_pct, bool) and math.isfinite(net_pct):
                meta["realized_r"] = net_pct / risk_pct
        tp_fraction = position.tp_distance_pct
        if (
            position.max_profit_pct > 0
            and isinstance(tp_fraction, (int, float))
            and not isinstance(tp_fraction, bool)
            and math.isfinite(tp_fraction)
            and tp_fraction > 0
        ):
            tp_pct = float(tp_fraction) * 100.0
            meta["tp_progress_at_peak"] = position.max_profit_pct / tp_pct
            meta["tp_reached_at_peak"] = position.max_profit_pct >= tp_pct
        for key in (
            "pnl_gross_pct",
            "pnl_net_pct",
            "pnl_net_quote",
            "pnl_currency",
            "pnl_costs_complete",
            "pnl_entry_fee",
            "pnl_exit_fee",
        ):
            value = pnl_details.get(key)
            if value is not None:
                meta[key] = value
        return meta

    @staticmethod
    def _stop_quality_metadata(
        position: Position, exit_timestamp: datetime | None
    ) -> dict[str, Any]:

        exit_at = exit_timestamp or datetime.now(UTC)
        if exit_at.tzinfo is None:
            exit_at = exit_at.replace(tzinfo=UTC)
        hold_minutes = max(0.0, (exit_at - position.entry_time).total_seconds() / 60.0)
        stop = position.initial_stop_loss if position.initial_stop_loss is not None else position.stop_loss
        target = position.initial_take_profit if position.initial_take_profit is not None else position.take_profit
        atr = position.atr_at_entry
        sl_multiple = None
        tp_multiple = None
        if math.isfinite(atr) and atr > 0:
            sl_multiple = abs(position.entry_price - stop) / atr
            tp_multiple = abs(target - position.entry_price) / atr
        modified = False
        if position.initial_stop_loss is not None:
            modified = not math.isclose(
                position.stop_loss, position.initial_stop_loss, rel_tol=1e-9, abs_tol=1e-12
            )
        audit_ready = bool(
            sl_multiple is not None
            and tp_multiple is not None
            and math.isfinite(sl_multiple)
            and sl_multiple > 0
            and math.isfinite(tp_multiple)
            and tp_multiple > 0
            and math.isfinite(atr)
            and atr > 0
        )
        return {
            "entry_price": position.entry_price,
            "exit_epoch": exit_at.timestamp(),
            "exit_timestamp": exit_at.isoformat(),
            "hold_minutes": round(hold_minutes, 2),
            "sl_atr_multiple": round(sl_multiple, 4) if sl_multiple is not None else None,
            "tp_atr_multiple": round(tp_multiple, 4) if tp_multiple is not None else None,
            "stop_modified_before_exit": modified,
            "post_exit_audit_pending": audit_ready,
        }

    def track_position_update(
        self,
        position: Position,
        old_sl: float,
        old_tp: float,
        new_sl: float,
        new_tp: float,
        current_price: float,
        current_pnl_pct: float,
        market_conditions: MarketConditions,
        tightening_evaluation: TighteningEvaluation | None = None,
        timeframe_minutes: int | None = None,
    ) -> None:

        conditions = market_conditions
        exit_execution_context = build_exit_execution_context_from_position(position)
        sl_moved = new_sl != old_sl
        tp_moved = new_tp != old_tp
        if sl_moved and not tp_moved:
            action_type = "SL_TRAIL"
        elif tp_moved and not sl_moved:
            action_type = "TP_EXTEND"
        elif sl_moved and tp_moved:
            action_type = "BOTH"
        else:
            return
        market_context = build_context_string_from_classified_values(
            MarketSnapshot.from_conditions(conditions, exit_execution_context)
        )
        update_id = f"update_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S_%f')}_{uuid4().hex[:8]}"
        reasoning_str = f"Moved {action_type}: SL {old_sl:.2f}→{new_sl:.2f}, TP {old_tp:.2f}→{new_tp:.2f}"
        position_entry_timestamp = position.entry_time.isoformat()
        position_entry_trade_id = self.dedup_id(position)
        position_id = f"{position.symbol}|{position_entry_timestamp}"
        entry_price = position.entry_price
        old_sl_dist = abs(old_sl - entry_price) / entry_price if entry_price else 0.0
        new_sl_dist = abs(new_sl - entry_price) / entry_price if entry_price else 0.0
        policy_meta: dict = {}
        if tightening_evaluation is not None:
            policy_meta = {
                "is_tightening": tightening_evaluation.is_tightening,
                "price_progress": round(tightening_evaluation.price_progress, 4),
                "base_min_progress": round(tightening_evaluation.base_min_progress, 4),
                "effective_min_progress": round(tightening_evaluation.effective_min_progress, 4),
                "policy_source": tightening_evaluation.source,
                "policy_allowed": tightening_evaluation.allowed,
                "policy_reason": tightening_evaluation.reason[:200],
            }
        self.vector_memory.store_experience(
            trade_id=update_id,
            market_context=market_context,
            outcome="UPDATE",
            pnl_pct=current_pnl_pct,
            direction=position.direction,
            confidence=position.confidence,
            reasoning=reasoning_str,
            metadata={
                "action_type": action_type,
                "current_price": current_price,
                "sl_change": new_sl - old_sl,
                "tp_change": new_tp - old_tp,
                "pnl_at_update": current_pnl_pct,
                "adx_at_update": conditions.adx,
                "volatility": conditions.volatility,
                "position_entry_timestamp": position_entry_timestamp,
                "position_entry_trade_id": position_entry_trade_id,
                "position_id": position_id,
                "entry_price": entry_price,
                "old_stop_loss": old_sl,
                "new_stop_loss": new_sl,
                "old_take_profit": old_tp,
                "new_take_profit": new_tp,
                "old_sl_distance_pct": round(old_sl_dist, 4),
                "new_sl_distance_pct": round(new_sl_dist, 4),
                **self._timeframe_metadata(timeframe_minutes),
                **policy_meta,
                **exit_execution_context.to_dict(),
            }
        )
        self.logger.debug("Tracked position update: %s at %s%% PnL", action_type, f"{current_pnl_pct:+.1f}")
