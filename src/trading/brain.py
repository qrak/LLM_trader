

import math
from datetime import datetime
from typing import TYPE_CHECKING, Any

from src.logger.logger import Logger
from src.utils.prompt_budget import PromptBudgetPolicy

from .brain_context import BrainContextProvider
from .brain_exit_profiles import ExitProfileResolver
from .brain_experience import BrainExperienceRecorder
from .brain_patterns import TradePatternAnalyzer
from .brain_reflection import BrainReflectionEngine
from .data_models import (
    ExitExecutionContext,
    MarketSnapshot,
    Position,
    TradeDecision,
)
from .executor_reconciliation import (
    LESSON_SKIPPED_FILL_DIVERGENCE,
    LESSON_SKIPPED_NO_EVIDENCE,
    ExitRecords,
    PaperExitEvidence,
)
from .post_exit_audit import PostExitAuditService
from .stop_loss_tightening_policy import StopLossTighteningPolicy, TighteningEvaluation
from .vector_memory import VectorMemoryService

if TYPE_CHECKING:
    from .data_models import MarketConditions

if TYPE_CHECKING:
    from src.managers.persistence_manager import PersistenceManager


class TradingBrainService:
    SCALPING_REFLECTION_INTERVAL = 10
    INTRADAY_REFLECTION_INTERVAL = 7
    SWING_REFLECTION_INTERVAL = 5
    POSITION_REFLECTION_INTERVAL = 3

    @classmethod
    def _derive_reflection_interval(cls, timeframe_minutes: int) -> int:

        try:
            minutes = int(timeframe_minutes)
        except (TypeError, ValueError) as exc:
            raise ValueError("timeframe_minutes must be a positive integer") from exc
        if minutes <= 0:
            raise ValueError("timeframe_minutes must be a positive integer")
        if minutes < 60:
            return cls.SCALPING_REFLECTION_INTERVAL
        if minutes < 240:
            return cls.INTRADAY_REFLECTION_INTERVAL
        if minutes < 1440:
            return cls.SWING_REFLECTION_INTERVAL
        return cls.POSITION_REFLECTION_INTERVAL

    def __init__(
        self,
        logger: Logger,
        persistence: "PersistenceManager",
        vector_memory: VectorMemoryService,
        exit_execution_context: "ExitExecutionContext | None" = None,
        timeframe_minutes: int | None = None,
        tightening_policy: StopLossTighteningPolicy | None = None,
        post_mortem_repo: Any | None = None,
        prompt_budget: PromptBudgetPolicy | None = None,
        max_position_size: float | None = None,
    ):

        if timeframe_minutes is None:
            raise ValueError("timeframe_minutes is required for TradingBrainService")
        try:
            minutes = int(timeframe_minutes)
        except (TypeError, ValueError) as exc:
            raise ValueError("timeframe_minutes must be a positive integer") from exc
        if minutes <= 0:
            raise ValueError("timeframe_minutes must be a positive integer")
        self.logger = logger
        self.persistence = persistence
        self.vector_memory = vector_memory
        self._default_exit_execution_context: ExitExecutionContext = exit_execution_context or ExitExecutionContext()
        self._timeframe_minutes: int = minutes
        if tightening_policy is None:
            raise ValueError("tightening_policy is required for TradingBrainService")
        self._tightening_policy: StopLossTighteningPolicy = tightening_policy
        self.exit_profiles = ExitProfileResolver(self._default_exit_execution_context)
        self.pattern_analyzer = TradePatternAnalyzer(self.exit_profiles)
        self.reflection_engine = BrainReflectionEngine(
            logger=self.logger,
            vector_memory=self.vector_memory,
            analyzer=self.pattern_analyzer,
            exit_profiles=self.exit_profiles,
        )
        self.experience_recorder = BrainExperienceRecorder(
            logger=self.logger,
            vector_memory=self.vector_memory,
            pattern_analyzer=self.pattern_analyzer,
            default_exit_execution_context=self._default_exit_execution_context,
        )
        self.post_exit_audit = PostExitAuditService(self.logger, self.vector_memory)
        self.context_provider = BrainContextProvider(
            vector_memory=self.vector_memory,
            exit_profiles=self.exit_profiles,
            post_mortem_repo=post_mortem_repo,
            logger=self.logger,
            prompt_budget=prompt_budget,
            max_position_size=max_position_size,
            pattern_analyzer=self.pattern_analyzer,
        )
        self._reflection_interval: int = self._derive_reflection_interval(timeframe_minutes)
        self.logger.debug(
            "Trading brain reflection interval: every %s closed trades",
            self._reflection_interval,
        )

        self._trade_count: int = self.vector_memory.trade_count

    def update_from_closed_trade(
        self,
        position: Position,
        close_price: float,
        close_reason: str,
        market_conditions: "MarketConditions",
        entry_decision: TradeDecision | None = None,
        evidence: Any | None = None,
        *,
        retry: bool = False,
        exit_timestamp: datetime | None = None,
    ) -> bool:

        learnable, reason = ExitRecords.is_learnable(evidence)
        if not ExitRecords.entry_is_learnable(position, evidence):
            learnable, reason = False, f"entry {ExitRecords.verification_gap_reason(position.entry_execution_quality)}"
        if not learnable:
            self.logger.warning(
                "%s (%s) | %s %s",
                LESSON_SKIPPED_FILL_DIVERGENCE
                if ExitRecords.close_fill_is_divergent(position.entry_execution_quality, evidence)
                else LESSON_SKIPPED_NO_EVIDENCE,
                reason, position.symbol, close_reason,
            )
            return False
        self.context_provider.clear_stats_cache()
        already_stored = retry and self.vector_memory.experience_exists(
            self.experience_recorder.dedup_id(position)
        )
        exit_fee = TradingBrainService._known_exit_fee(position, evidence)
        pnl_details = position.realized_pnl(close_price, exit_fee)
        recorded = self.experience_recorder.record_closed_trade(
            position=position,
            close_price=close_price,
            close_reason=close_reason,
            entry_decision=entry_decision,
            market_conditions=market_conditions,
            timeframe_minutes=self._timeframe_minutes,
            pnl_pct=pnl_details["pnl_net_pct"],
            pnl_details=pnl_details,
            evidence=evidence,
            exit_timestamp=exit_timestamp,
        )
        if recorded is None:
            return False
        if already_stored:
            if self._trade_count >= self.vector_memory.trade_count:
                return True
            self._trade_count = self.vector_memory.trade_count
        else:
            self._trade_count += 1
        if self._trade_count % self._reflection_interval == 0:
            self.trigger_reflection()
            self.trigger_loss_reflection()
            self.trigger_ai_mistake_reflection()
            self.trigger_stop_reflection()
            self.retire_contradicted_rules()
        return True

    @staticmethod
    def _known_exit_fee(position: Position, evidence: Any) -> float | None:
        if evidence is None:
            return None
        if isinstance(evidence, dict):
            fee = evidence.get("fee")
            currency = evidence.get("fee_currency")
        else:
            fee = getattr(evidence, "fee", None)
            currency = getattr(evidence, "fee_currency", None)
        if isinstance(fee, bool) or not isinstance(fee, (int, float)):
            return None
        fee = float(fee)
        if not math.isfinite(fee) or fee < 0:
            return None
        if isinstance(evidence, PaperExitEvidence):
            return fee
        quote = position.symbol.rsplit("/", 1)[-1].strip().upper() if "/" in position.symbol else ""
        if not quote or not isinstance(currency, str):
            return None
        return fee if currency.strip().upper() == quote else None

    def get_context(self, snapshot: MarketSnapshot) -> str:

        return self.context_provider.get_context(snapshot)

    def resolve_post_exit_audits(self, symbol: str, candles: Any) -> int:

        try:
            resolved = self.post_exit_audit.resolve_pending(symbol, candles)
        except Exception as e:  # noqa: BLE001
            self.logger.warning("Post-exit audit failed: %s", e)
            return 0
        if resolved:
            self.context_provider.clear_stats_cache()
            self.trigger_stop_reflection()
            self.logger.info("Resolved %s post-exit stop/TP audits", resolved)
        return resolved

    def get_dynamic_thresholds(self) -> dict[str, Any]:

        thresholds = self.context_provider.get_dynamic_thresholds()
        base_threshold = self._tightening_policy.get_base_threshold(self._timeframe_minutes)
        effective_threshold, source = self._tightening_policy.resolve_effective_threshold(
            base_threshold, thresholds
        )
        thresholds["sl_tightening_pct"] = round(effective_threshold * 100)
        thresholds["sl_tightening_source"] = source
        thresholds["sl_breakeven_progress_pct"] = round(
            self._tightening_policy.breakeven_progress * 100, 3
        )
        sl_payload: dict[str, Any] = dict(thresholds.get("sl_tightening") or {})
        sl_payload["base_threshold"] = base_threshold
        sl_payload["effective_threshold"] = effective_threshold
        sl_payload["effective_threshold_pct"] = round(effective_threshold * 100)
        sl_payload["source"] = source
        thresholds["sl_tightening"] = sl_payload

        return thresholds

    def trigger_reflection(self) -> None:

        self.reflection_engine.trigger_reflection()

    def trigger_loss_reflection(self) -> None:

        self.reflection_engine.trigger_loss_reflection()

    def trigger_ai_mistake_reflection(self) -> None:

        self.reflection_engine.trigger_ai_mistake_reflection()

    def trigger_stop_reflection(self) -> None:

        self.reflection_engine.trigger_stop_reflection()

    def retire_contradicted_rules(self) -> list[str]:

        return self.reflection_engine.retire_contradicted_rules()

    def track_position_update(
        self,
        position: Position,
        old_sl: float,
        old_tp: float,
        new_sl: float,
        new_tp: float,
        current_price: float,
        current_pnl_pct: float,
        market_conditions: "MarketConditions",
        tightening_evaluation: TighteningEvaluation | None = None,
    ) -> None:

        self.experience_recorder.track_position_update(
            position=position,
            old_sl=old_sl,
            old_tp=old_tp,
            new_sl=new_sl,
            new_tp=new_tp,
            current_price=current_price,
            current_pnl_pct=current_pnl_pct,
            market_conditions=market_conditions,
            tightening_evaluation=tightening_evaluation,
            timeframe_minutes=self._timeframe_minutes,
        )
