

import asyncio
import math
from dataclasses import replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from src.logger.logger import Logger
from src.utils.format_utils import FormatUtils
from src.utils.timeframe_validator import TimeframeValidator

from .account import TradingAccountService
from .brain import TradingBrainService
from .cycle_state import hash_decision
from .data_models import (
    ENTRY_SIGNALS,
    FILL_DIVERGENCE_MARKER,
    LocalExitRequest,
    MarketConditions,
    Position,
    TradeDecision,
    UnconfirmedIntentAlert,
)
from .entry_ev import EntryEVGate
from .executor_reconciliation import (
    LESSON_SKIPPED_ALREADY_LEARNED,
    LESSON_SKIPPED_FILL_DIVERGENCE,
    LESSON_SKIPPED_NO_EVIDENCE,
    LESSON_SKIPPED_NO_POST_MORTEM,
    MAX_LEARNED_EXIT_EVENTS,
    ExecutorReconciliationMixin,
    ExitEvidence,
    ExitRecords,
    LocalPositionReconciliation,
    PaperExitEvidence,
    PositionIntentLedger,
    position_identity,
)
from .guards.pipeline import GuardPipeline
from .lifecycle import (
    INTENT_ACTION_CLOSE,
    INTENT_ACTION_UPDATE,
    INTENT_CONFIRMED,
    INTENT_LOCAL_ONLY,
    INTENT_PENDING,
    INTENT_REFUSED,
    INTENT_UNKNOWN,
    VERIFICATION_EXCHANGE_VERIFIED,
    VERIFICATION_EXECUTOR_REPORTED,
    LifecycleProjection,
)
from .memory import TradingMemoryService
from .position_management import PositionManagementMixin
from .position_time_decay_policy import PositionTimeDecayPolicy
from .statistics import TradingStatisticsService
from .stop_loss_tightening_policy import StopLossTighteningPolicy, TighteningEvaluation
from .strategy_profile import (
    StrategyProfilePolicy,
    normalize_strategy_profile,
    strategy_profile_policy,
)

if TYPE_CHECKING:
    from src.config.loader import Config
    from src.dashboard.dashboard_state import DashboardState
    from src.managers.persistence_manager import PersistenceManager
    from src.managers.risk_manager import RiskManager

    from .market_conditions_extractor import MarketConditionsExtractor


class TradingStrategy(ExecutorReconciliationMixin, PositionManagementMixin):

    def __init__(
        self,
        logger: Logger,
        persistence: "PersistenceManager",
        brain_service: TradingBrainService,
        statistics_service: TradingStatisticsService,
        memory_service: TradingMemoryService,
        risk_manager: "RiskManager",
        config: "Config",
        position_extractor=None,
        conditions_extractor: "MarketConditionsExtractor | None" = None,
        dashboard_state: "DashboardState | None" = None,
        tightening_policy: StopLossTighteningPolicy | None = None,
        guard_pipeline: GuardPipeline | None = None,
        post_mortem_service: Any | None = None,
        account: TradingAccountService | None = None,
        portfolio_risk_policy: Any | None = None,
        learned_rule_filter: Any | None = None,
    ):

        self.logger = logger
        self.persistence = persistence
        self.brain_service = brain_service
        self.statistics_service = statistics_service
        self.memory_service = memory_service
        self.risk_manager = risk_manager
        self.config = config
        self.strategy_profile = normalize_strategy_profile(
            getattr(config, "STRATEGY_PROFILE", None)
        )
        self._strategy_profile_policy: StrategyProfilePolicy = strategy_profile_policy(
            self.strategy_profile
        )
        if self._strategy_profile_policy.paper_only and not bool(
            getattr(config, "PAPER_MODE", False)
        ):
            raise ValueError(
                f"Strategy profile '{self.strategy_profile}' is paper-only; "
                "disable the executor or use profile 'default'"
            )
        self.extractor = position_extractor
        self.dashboard_state = dashboard_state

        self._conditions = conditions_extractor
        if self._conditions is None:
            from .market_conditions_extractor import MarketConditionsExtractor
            self._conditions = MarketConditionsExtractor(logger)

        self.guard_pipeline = guard_pipeline
        self.post_mortem_service = post_mortem_service
        self.account = account
        self.portfolio_risk_policy = portfolio_risk_policy
        self.learned_rule_filter = learned_rule_filter
        self._entry_ev_gate = EntryEVGate()
        self._http_client = None
        self._last_executor_position_payload: dict | None = None

        self.current_position: Position | None = self.persistence.load_position()
        self._apply_paper_mode(self.current_position)

        self._executor_side_exit_reason: str | None = self.persistence.load_pending_exit_report()
        self._state_divergence: str | None = None
        self._local_exit_request: LocalExitRequest | None = None
        self._pending_local_close_decision: TradeDecision | None = None
        self._pending_local_update_decision: TradeDecision | None = None

        self._position_transition_lock: asyncio.Lock | None = None
        self._booked_exit_events: set[str] = set()
        self._position_intent_ledger: PositionIntentLedger | None = None
        self._unconfirmed_intent_alert: UnconfirmedIntentAlert | None = None
        self._unconfirmed_intent_alert_at: datetime | None = None
        self._rejected_intent_alert: str | None = None
        self._last_booked_exit: dict[str, Any] | None = None
        self._last_reconciliation: LocalPositionReconciliation | None = None
        self._learned_exit_events: set[str] = set()
        self._postmortem_lessons: set[str] = set()

        self._tf_minutes: int = TimeframeValidator.to_minutes(config.TIMEFRAME)

        self._tightening_policy: StopLossTighteningPolicy = (
            tightening_policy if tightening_policy is not None else StopLossTighteningPolicy()
        )
        self._time_decay_policy = PositionTimeDecayPolicy()

        self._last_sl_tightening_evaluation: TighteningEvaluation | None = None
        self._last_floor_override: str | None = None
        self._metrics_debounce_seconds = 1.0
        self._metrics_save_task: asyncio.Task[None] | None = None
        self._metrics_save_identity: str | None = None
        self._metrics_dirty = False

        if self.current_position is not None and self.current_position.paper:
            self._recover_paper_close(self.current_position)
        if self.current_position:
            self.logger.info(
                "Loaded existing position: %s %s @ $%s",
                self.current_position.direction, self.current_position.symbol,
                FormatUtils.fmt_price(self.current_position.entry_price),
            )

        try:
            expected_symbol = config.CRYPTO_PAIR if config else None
            state_warnings = self.persistence.validate_loaded_position(expected_symbol)
            for warning in state_warnings:
                self.logger.warning("STARTUP STATE WARNING: %s", warning)
        except Exception as e:  # noqa: BLE001
            self.logger.warning("Could not validate loaded position: %s", e)

    def set_dashboard_state(self, dashboard_state: "DashboardState | None") -> None:

        self.dashboard_state = dashboard_state

    async def _record_trade_decision(self, decision: TradeDecision) -> int:

        row_id = await self.persistence.async_save_trade_decision(decision)
        self.memory_service.add_decision(decision)
        return row_id

    async def _update_live_metrics(
        self, current_price: float, *, persist_metrics: bool = True
    ) -> bool:

        if not self._usable_exit_price(current_price):
            return False
        async with self._position_lock():
            position = self.current_position
            if not position:
                return False
            before = (position.max_drawdown_pct, position.max_profit_pct, position.max_profit_at)
            position.update_metrics(current_price)
            metrics_changed = before != (
                position.max_drawdown_pct, position.max_profit_pct, position.max_profit_at
            )
            floor = self._tightening_policy.profit_lock_floor(
                position, current_price, allow_breached=True
            )
            if floor is not None and self._stop_is_tighter(floor, position.stop_loss):
                old_sl = position.stop_loss
                old_sl_source = position.sl_source
                events = list(position.profit_lock_events)
                event = self._profit_lock_event(position, old_sl, floor, position.max_profit_pct)
                if event is not None:
                    events.append(event)
                self.current_position = replace(
                    position, stop_loss=floor, sl_source="policy", profit_lock_events=events
                )
                await self.persistence.async_save_position(self.current_position)
                await self._record_profit_lock_update(
                    old_sl, floor, current_price, old_sl_source, event
                )
                return True
            if metrics_changed and persist_metrics:
                await self.persistence.async_save_position(position)
            return True

    async def record_market_print(self, current_price: float) -> bool:

        if not self._usable_exit_price(current_price):
            return False
        async with self._position_lock():
            position = self.current_position
            if position is None:
                return False
            before = (position.max_drawdown_pct, position.max_profit_pct, position.max_profit_at)
            position.update_metrics(current_price)
            changed = before != (
                position.max_drawdown_pct, position.max_profit_pct, position.max_profit_at
            )
            if not changed:
                return False
            identity = position_identity(position)
            self._metrics_dirty = True
            if (
                self._metrics_save_task is None
                or self._metrics_save_task.done()
                or self._metrics_save_identity != identity
            ):
                self._metrics_save_identity = identity
                self._metrics_save_task = asyncio.create_task(
                    self._flush_position_metrics(identity)
                )
            return True

    async def _flush_position_metrics(self, identity: str) -> None:

        current_task = asyncio.current_task()
        try:
            while True:
                await asyncio.sleep(self._metrics_debounce_seconds)
                async with self._position_lock():
                    position = self.current_position
                    if position is None or position_identity(position) != identity:
                        if self._metrics_save_task is current_task:
                            self._metrics_dirty = False
                            self._metrics_save_task = None
                            self._metrics_save_identity = None
                        return
                    if not self._metrics_dirty:
                        if self._metrics_save_task is current_task:
                            self._metrics_save_task = None
                            self._metrics_save_identity = None
                        return
                    try:
                        await self.persistence.async_save_position(position)
                    except Exception as e:  # noqa: BLE001
                        self.logger.warning("Failed to persist position metrics: %s", e)
                        if self._metrics_save_task is current_task:
                            self._metrics_dirty = False
                            self._metrics_save_task = None
                            self._metrics_save_identity = None
                        return
                    self._metrics_dirty = False
        except asyncio.CancelledError:
            if self._metrics_save_task is current_task:
                self._metrics_save_task = None
                self._metrics_save_identity = None
            raise

    async def _record_profit_lock_update(
        self,
        old_sl: float,
        new_sl: float,
        current_price: float,
        old_sl_source: str,
        profit_lock_event: dict[str, Any] | None,
    ) -> None:

        position = self.current_position
        if position is None:
            return
        order_id = f"profit-lock-{datetime.now(UTC).strftime('%Y%m%d%H%M%S%f')}"
        reason = (
            f"Bot profit lock — SL moved from ${old_sl:,.2f} to ${new_sl:,.2f} "
            f"after peak unrealized profit reached {position.max_profit_pct:.2f}%"
        )
        decision = TradeDecision(
            timestamp=datetime.now(UTC),
            symbol=position.symbol,
            action="UPDATE",
            confidence=position.confidence,
            price=current_price,
            stop_loss=new_sl,
            take_profit=position.take_profit,
            fee=0.0,
            reasoning=reason,
            order_id=order_id,
        )
        live = self._executor_query_available()
        self.register_position_intent(
            INTENT_ACTION_UPDATE,
            position.symbol,
            order_id=order_id,
            position_id=position_identity(position),
            state=INTENT_PENDING if live else INTENT_LOCAL_ONLY,
            payload={
                "old_stop_loss": old_sl,
                "old_take_profit": position.take_profit,
                "new_stop_loss": new_sl,
                "new_take_profit": position.take_profit,
                "old_sl_source": old_sl_source,
                "old_tp_source": position.tp_source,
                "new_sl_source": position.sl_source,
                "new_tp_source": position.tp_source,
                "profit_lock_event_timestamps": (
                    [profit_lock_event["timestamp"]] if profit_lock_event else []
                ),
                "bot_override": reason.removeprefix("Bot profit lock — "),
            },
            detail=(
                "profit lock tightened the local stop; the executor UPDATE awaits confirmation"
                if live else "profit lock tightened the stop in local bookkeeping"
            ),
        )
        await self._record_trade_decision(decision)
        if live:
            self._pending_local_update_decision = decision
        self.logger.warning(
            "PROFIT LOCK %s: SL %s → %s at price %s (peak profit %.2f%%)",
            position.symbol, f"{old_sl:,.2f}", f"{new_sl:,.2f}",
            f"{current_price:,.2f}", position.max_profit_pct,
        )

    @staticmethod
    def _usable_exit_price(price: float | None) -> bool:

        return price is not None and not isinstance(price, bool) and math.isfinite(price) and price > 0

    async def check_position(self, current_price: float) -> str | None:

        if not await self._update_live_metrics(current_price):
            return None

        if self.current_position.is_stop_hit(current_price):  # type: ignore
            return await self._close_on_exit("stop_loss", current_price)

        if self.current_position.is_target_hit(current_price):  # type: ignore
            return await self._close_on_exit("take_profit", current_price)

        return None

    async def check_stop_loss(self, current_price: float) -> str | None:

        if not await self._update_live_metrics(current_price):
            return None

        if self.current_position.is_stop_hit(current_price):  # type: ignore
            return await self._close_on_exit("stop_loss", current_price)

        return None

    async def check_take_profit(self, current_price: float) -> str | None:

        if not await self._update_live_metrics(current_price):
            return None

        if self.current_position.is_target_hit(current_price):  # type: ignore
            return await self._close_on_exit("take_profit", current_price)

        return None

    async def check_reference_exit(
        self,
        current_price: float,
        *,
        target_price: float | None = None,
        evaluate_target: bool = True,
    ) -> str | None:

        position = self.current_position
        if position is None:
            return None
        if not await self._update_live_metrics(current_price, persist_metrics=False):
            return None
        position = self.current_position
        if position is None:
            return None
        if position.is_stop_hit(current_price):
            return await self._close_on_exit("stop_loss", current_price)
        effective_target = target_price if target_price is not None else current_price
        if evaluate_target and position.is_target_hit(effective_target):
            return await self._close_on_exit("take_profit", effective_target)
        return None

    def executor_query_available(self) -> bool:

        return self._executor_query_available()

    async def _close_on_exit(self, reason: str, current_price: float) -> str | None:

        position = self.current_position
        if position is None:
            return None

        position_key = position_identity(position)
        symbol = position.symbol
        ledger = self.position_intents()
        intent_key = self.intent_identity(INTENT_ACTION_CLOSE, symbol, position_id=position_key)
        previous_intent = ledger.get(intent_key)
        self._local_exit_request_was_pending = bool(
            previous_intent is not None and previous_intent.state == INTENT_PENDING
        )

        if self._executor_query_available():
            existing = previous_intent
            order_id = (
                existing.order_id
                if existing is not None
                and existing.state in (INTENT_PENDING, INTENT_UNKNOWN)
                and existing.order_id
                else None
            ) or f"close-{datetime.now(UTC).strftime('%Y%m%d%H%M%S%f')}"
            self.register_position_intent(
                INTENT_ACTION_CLOSE,
                symbol,
                order_id=order_id,
                position_id=position_key,
                detail=(
                    f"the local exit condition ({reason}) triggered at price "
                    f"{FormatUtils.fmt_price(current_price)} — CLOSE intent; the ticker price is NOT the exit "
                    f"price and books nothing"
                ),
                payload={
                    "local_exit_reason": reason,
                    "observed_price": current_price,
                    "source": "local_monitor",
                },
            )
            self._pending_local_close_decision = TradeDecision(
                timestamp=datetime.now(UTC),
                symbol=symbol,
                action="CLOSE",
                confidence=position.confidence,
                price=current_price,
                stop_loss=position.stop_loss,
                take_profit=position.take_profit,
                quantity=position.size,
                fee=0.0,
                reasoning=(
                    f"The local exit condition ({reason}) triggered at price "
                    f"{FormatUtils.fmt_price(current_price)}. The exit is NOT booked: booking happens "
                    f"only from the executor's fill evidence."
                ),
                order_id=order_id,
            )
            state = INTENT_PENDING
            note = (
                f"the local exit condition {reason} triggered at price {FormatUtils.fmt_price(current_price)} — "
                f"a CLOSE intent was sent to the executor; the local position STAYS, history and "
                f"statistics unchanged, until fill evidence appears (the ticker price does not "
                f"book an exit)"
            )
        else:
            return await self._book_paper_exit(reason, current_price)

        self._local_exit_request = LocalExitRequest(
            reason=reason,
            observed_price=current_price,
            state=state,
            intent_key=intent_key,
            order_id=order_id,
            detail=note,
        )
        self._log_local_exit_condition(reason, current_price, state)
        self._raise_unconfirmed_intent_alert(note, intent_key)
        return None

    async def _book_paper_exit(self, reason: str, current_price: float) -> str | None:
        async with self._position_lock():
            position = self.current_position
            if position is None:
                return None
            recovered_reason = await asyncio.to_thread(self._recover_paper_close, position)
            if recovered_reason is not None:
                return recovered_reason
            if not self._usable_exit_price(current_price):
                self.logger.warning("Paper close skipped: invalid market price %r", current_price)
                return None
            fill_price = self._paper_fill_price(current_price, position.direction, exiting=True)
            if not self._usable_exit_price(fill_price):
                self.logger.warning("Paper close skipped: invalid simulated fill price %r", fill_price)
                return None
            try:
                conditions = self._conditions.build_conditions_from_position(position)
            except Exception:  # noqa: BLE001
                conditions = None
            if conditions is None:
                conditions = position.conditions_at_entry
            fee = abs(position.size) * fill_price * getattr(
                self.config, "TRANSACTION_FEE_PERCENT", 0.0
            )
            evidence = PaperExitEvidence(
                price=fill_price,
                quantity=position.size,
                event_id=f"paper-{position_identity(position)}",
                fee=fee,
                fee_currency=position.symbol.split("/")[-1],
            )
            await self.close_position(
                reason,
                fill_price,
                conditions,
                exit_fee=fee,
                fee_source="paper fee (simulated)",
                filled_quantity=position.size,
                evidence=evidence,
            )
            return reason

    def _confirm_paper_close(self, position: Position, reason: str, price: float) -> None:
        self.register_position_intent(
            INTENT_ACTION_CLOSE,
            position.symbol,
            position_id=position_identity(position),
            state=INTENT_CONFIRMED,
            detail=f"paper mode: the {reason} exit was booked at the simulated fill price {FormatUtils.fmt_price(price)}",
            payload={"local_exit_reason": reason, "observed_price": price, "source": "paper_simulation"},
        )

    def _recover_paper_close(self, position: Position) -> str | None:
        row = self.persistence.sqlite_history.get_paper_close(f"paper-{position_identity(position)}")
        if not isinstance(row, dict):
            return None
        reason = row["execution_quality"]["paper_close_reason"]
        self._confirm_paper_close(position, reason, row["price"])
        self.statistics_service.recalculate(self.config.DEMO_QUOTE_CAPITAL)
        self.persistence.save_position(None, strict=True)
        self.current_position = None
        self.logger.info("Recovered already booked paper %s exit for %s", reason, position.symbol)
        return reason

    def _apply_paper_mode(self, position: Position | None) -> None:

        if getattr(self.config, "PAPER_MODE", False):
            self.logger.warning(
                "⚠️  PAPER MODE — the executor is disabled: exits are simulated at production "
                "prices (SL %s, TP %s). Nothing is sent to the exchange.",
                self.config.STOP_LOSS_CHECK_INTERVAL,
                self.config.TAKE_PROFIT_CHECK_INTERVAL,
            )
            if position is None:
                return
            if not position.paper:
                position.paper = True
                self.persistence.save_position(position, strict=True)
                self.logger.warning(
                    "PAPER MODE: adopting the open %s %s (entry %s, SL %s, TP %s). Any "
                    "protection order still resting on the venue is NOT cancelled here — cancel "
                    "it manually; its fill can no longer reach this book.",
                    position.direction, position.symbol,
                    FormatUtils.fmt_price(position.entry_price),
                    FormatUtils.fmt_price(position.stop_loss),
                    FormatUtils.fmt_price(position.take_profit),
                )
            return
        if position is not None and position.paper:
            raise RuntimeError(
                "Refusing to start: EXECUTOR_API_ENABLED is true but positions.json holds a "
                "paper-created position. Close it in paper mode (or clear the position) first — "
                "the executor has no matching venue position."
            )

    def _log_local_exit_condition(self, reason: str, current_price: float, state: str) -> None:

        if self._local_exit_request_was_pending:
            self.logger.debug(
                "Local exit condition %s still pending @ %s (state=%s, position kept)",
                reason, current_price, state,
            )
            return
        self.logger.critical(
            "LOCAL EXIT CONDITION %s hit @ %s — NOTHING booked locally (state=%s, position kept)",
            reason, current_price, state,
        )

    def take_local_exit_request(self) -> "LocalExitRequest | None":

        request = self._local_exit_request
        self._local_exit_request = None
        return request

    def take_pending_local_close_decision(self) -> TradeDecision | None:

        decision = self._pending_local_close_decision
        self._pending_local_close_decision = None
        return decision

    def take_pending_local_update_decision(self) -> TradeDecision | None:

        decision = self._pending_local_update_decision
        self._pending_local_update_decision = None
        return decision

    @staticmethod
    def _lesson_event_id(evidence: Any) -> str:
        if isinstance(evidence, dict):
            return str(evidence.get("event_id") or "")
        return str(getattr(evidence, "event_id", None) or "")

    @staticmethod
    def _lesson_evidence_payload(evidence: Any) -> dict[str, Any]:
        if isinstance(evidence, PaperExitEvidence):
            return {"kind": "paper", "data": evidence.to_dict()}
        if isinstance(evidence, ExitEvidence):
            return {"kind": "exit", "data": evidence.to_dict()}
        if isinstance(evidence, dict):
            return {"kind": "mapping", "data": dict(evidence)}
        return {"kind": "none", "data": None}

    @staticmethod
    def _lesson_evidence_from_payload(payload: dict[str, Any]) -> Any:
        kind = payload.get("kind")
        data = payload.get("data")
        if kind == "paper" and isinstance(data, dict):
            return PaperExitEvidence(**data)
        if kind == "exit" and isinstance(data, dict):
            return ExitEvidence(**data)
        if kind == "mapping" and isinstance(data, dict):
            return data
        return None

    @classmethod
    def _pending_lesson_payload(
        cls,
        position: Position,
        close_price: float,
        close_reason: str,
        entry_decision: TradeDecision | None,
        market_conditions: MarketConditions,
        evidence: Any,
        close_row_id: int,
        *,
        postmortem_confirmed: bool,
        exit_time: datetime | None = None,
    ) -> dict[str, Any]:
        return {
            "trade_id": (
                close_row_id
                if isinstance(close_row_id, int) and not isinstance(close_row_id, bool)
                else None
            ),
            "position_id": position_identity(position),
            "event_id": cls._lesson_event_id(evidence),
            "position": position.to_dict(),
            "close_price": close_price,
            "close_reason": close_reason,
            "exit_timestamp": exit_time.isoformat() if exit_time is not None else None,
            "entry_decision": (
                {
                    "action": str(entry_decision.action),
                    "confidence": str(entry_decision.confidence),
                    "reasoning": str(entry_decision.reasoning),
                }
                if entry_decision is not None
                else None
            ),
            "market_conditions": market_conditions.to_dict(),
            "evidence": cls._lesson_evidence_payload(evidence),
            "postmortem_confirmed": postmortem_confirmed,
        }

    @classmethod
    def _pending_lesson_kwargs(cls, payload: dict[str, Any]) -> dict[str, Any]:
        position = Position.from_dict(payload["position"])
        entry_decision = payload.get("entry_decision")
        exit_raw = payload.get("exit_timestamp")
        exit_timestamp = (
            datetime.fromisoformat(exit_raw)
            if isinstance(exit_raw, str) and exit_raw
            else None
        )
        return {
            "position": position,
            "close_price": float(payload["close_price"]),
            "close_reason": str(payload["close_reason"]),
            "entry_decision": (
                TradeDecision(
                    timestamp=datetime.now(UTC),
                    symbol=position.symbol,
                    action=str(entry_decision.get("action") or ""),
                    confidence=str(entry_decision.get("confidence") or ""),
                    price=position.entry_price,
                    reasoning=str(entry_decision.get("reasoning") or ""),
                )
                if entry_decision is not None
                else None
            ),
            "market_conditions": MarketConditions.from_dict(payload["market_conditions"]),
            "evidence": cls._lesson_evidence_from_payload(payload.get("evidence") or {}),
            "exit_timestamp": exit_timestamp,
        }

    async def _pending_lesson_postmortem_confirmed(self, payload: dict[str, Any]) -> bool | None:
        if payload.get("postmortem_confirmed") is True:
            return True
        trade_id = payload.get("trade_id")
        repository = getattr(self.post_mortem_service, "repository", None)
        lookup = getattr(repository, "get_post_mortem_for_trade", None)
        if (
            not isinstance(trade_id, int)
            or isinstance(trade_id, bool)
            or trade_id <= 0
            or lookup is None
        ):
            return False
        try:
            return bool(await asyncio.to_thread(lookup, trade_id))
        except Exception as e:  # noqa: BLE001
            self.logger.warning("Could not verify post-mortem for pending lesson %s: %s", trade_id, e)
            return None

    async def retry_pending_lessons(self) -> int:
        learned = 0
        try:
            pending = self.position_intents().pending_lessons()
        except Exception as e:  # noqa: BLE001
            self.logger.warning("Could not read pending Brain lessons: %s", e)
            return 0
        for lesson_id, payload in pending.items():
            if lesson_id in self._postmortem_lessons:
                continue
            self._postmortem_lessons.add(lesson_id)
            try:
                confirmed = await self._pending_lesson_postmortem_confirmed(payload)
                if confirmed is None:
                    self.logger.warning(
                        "Keeping pending Brain lesson %s until its post-mortem is readable", lesson_id
                    )
                    continue
                if not confirmed:
                    self.logger.warning("Skipping unconfirmed pending Brain lesson %s", lesson_id)
                    self.position_intents().skip_pending_lesson(lesson_id, "post-mortem not confirmed")
                    continue
                try:
                    kwargs = self._pending_lesson_kwargs(payload)
                except Exception as e:  # noqa: BLE001
                    self.logger.error("Skipping unreadable pending Brain lesson %s: %s", lesson_id, e)
                    self.position_intents().skip_pending_lesson(lesson_id, "unreadable payload")
                    continue
                learnable, _ = ExitRecords.is_learnable(kwargs["evidence"])
                if not learnable or not ExitRecords.entry_is_learnable(
                    kwargs["position"], kwargs["evidence"]
                ):
                    self.logger.warning("Skipping unverifiable pending Brain lesson %s", lesson_id)
                    self.position_intents().skip_pending_lesson(lesson_id, "unverifiable evidence")
                    continue
                try:
                    recorded = await asyncio.to_thread(
                        self.brain_service.update_from_closed_trade,
                        **kwargs,
                        retry=True,
                    )
                except Exception as e:  # noqa: BLE001
                    self.logger.error("Pending Brain lesson %s failed: %s", lesson_id, e)
                    continue
                if not recorded:
                    self.logger.warning("Pending Brain lesson %s was not stored", lesson_id)
                    continue
                self.position_intents().mark_lesson_learned(lesson_id)
                self._learned_exit_events.add(lesson_id)
                while len(self._learned_exit_events) > MAX_LEARNED_EXIT_EVENTS:
                    self._learned_exit_events.pop()
                learned += 1
                self.logger.info("Retried pending Brain lesson %s", lesson_id)
            finally:
                self._postmortem_lessons.discard(lesson_id)
        return learned

    @staticmethod
    def _booked_quantity(
        position: Position, filled_quantity: float | None
    ) -> tuple[float, str]:

        local = position.size
        if isinstance(filled_quantity, bool):
            return local, ""
        try:
            filled = float(filled_quantity)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return local, ""
        if not math.isfinite(filled) or filled <= 0:
            return local, ""
        if abs(filled - local) > max(1e-9, abs(local) * 0.01):
            return filled, (
                f" WARNING: the executor fill quantity {filled:.8f} differs from the local "
                f"size {local:.8f} — the fill quantity was booked."
            )
        return filled, ""

    async def close_position(
        self,
        reason: str,
        current_price: float,
        market_conditions: MarketConditions,
        *,
        exit_fee: float | None = None,
        fee_source: str | None = None,
        filled_quantity: float | None = None,
        evidence: Any | None = None,
        exit_time: datetime | None = None,
    ) -> None:

        if not self.current_position:
            return

        closed_position = replace(self.current_position)
        pnl = (
            closed_position.calculate_paper_pnl(current_price, exit_fee)
            if isinstance(evidence, PaperExitEvidence) else closed_position.calculate_pnl(current_price)
        )

        fee_text = self._commission_text(exit_fee, fee_source)
        learnable, refusal_reason = ExitRecords.is_learnable(evidence)
        entry_quality = closed_position.entry_execution_quality
        if (
            (entry_quality is not None or self.config.EXECUTOR_API_ENABLED)
            and not ExitRecords.entry_is_learnable(closed_position, evidence)
        ):
            learnable = False
            refusal_reason = f"entry {ExitRecords.verification_gap_reason(entry_quality)}"
        exit_quality = (
            evidence.to_dict()
            if evidence is not None and not isinstance(evidence, dict) else dict(evidence or {})
        )
        execution_quality = {"eligible": learnable, "entry": entry_quality, "exit": exit_quality, "reason": refusal_reason}
        paper_close = isinstance(evidence, PaperExitEvidence)
        paper_reason = reason
        if paper_close:
            execution_quality.update(paper=True, paper_close_id=evidence.event_id, paper_close_reason=paper_reason)
        divergent = ExitRecords.close_fill_is_divergent(entry_quality, evidence)
        if not learnable:
            marker = FILL_DIVERGENCE_MARKER if divergent else "EXECUTION UNVERIFIED"
            if marker not in reason:
                reason = f"{marker}: {refusal_reason}. {reason}"
        if filled_quantity is None:
            filled_quantity = getattr(evidence, "quantity", None)
        booked_quantity, quantity_note = self._booked_quantity(closed_position, filled_quantity)
        if quantity_note:
            self.logger.critical(
                "QUANTITY DIVERGENCE for %s on close (%s): booked the FILL amount",
                closed_position.symbol, reason,
            )

        pnl_text = f"P&L: {pnl:+.2f}%." if learnable else "Strategy P&L: excluded (unverified execution)."
        decision = TradeDecision(
            timestamp=exit_time or datetime.now(UTC),
            symbol=closed_position.symbol,
            action=f"CLOSE_{closed_position.direction}",
            confidence=closed_position.confidence,
            price=current_price,
            stop_loss=closed_position.stop_loss,
            take_profit=closed_position.take_profit,
            position_size=closed_position.size_pct,
            quote_amount=closed_position.quote_amount,
            quantity=booked_quantity,
            fee=exit_fee,
            execution_quality=execution_quality,
            reasoning=(
                f"Position closed: {reason}. {pnl_text} {fee_text}{quantity_note}"
            ),
        )

        self.logger.info("Closing %s position (%s) @ $%s, P&L: %s%%, %s", closed_position.direction, reason, FormatUtils.fmt_price(current_price), f"{pnl:+.2f}", fee_text)

        entry_decision = None
        try:
            entry_decision = self.persistence.get_entry_decision_for_position(
                closed_position.entry_time,
                symbol=closed_position.symbol,
            )
            if entry_decision:
                reasoning_preview = entry_decision.reasoning[:500] if entry_decision.reasoning else "(no reasoning)"
                self.logger.debug("Retrieved entry decision with reasoning: %s...", reasoning_preview)
            else:
                self.logger.warning("Could not retrieve entry decision from trade history")
        except Exception as e:  # noqa: BLE001
            self.logger.error("Error retrieving entry decision: %s", e)

        close_row_id = await self._record_trade_decision(decision)
        if paper_close:
            self._confirm_paper_close(closed_position, paper_reason, current_price)
        learn_key = self._lesson_event_id(evidence)
        lesson_ready = bool(
            learn_key
            and learnable
            and entry_decision is not None
            and self.post_mortem_service is not None
            and learn_key not in self._learned_exit_events
        )
        if lesson_ready:
            self._postmortem_lessons.add(learn_key)
            try:
                self.position_intents().record_pending_lesson(
                    learn_key,
                    self._pending_lesson_payload(
                        closed_position,
                        current_price,
                        reason,
                        entry_decision,
                        market_conditions,
                        evidence,
                        close_row_id,
                        postmortem_confirmed=False,
                        exit_time=decision.timestamp,
                    ),
                )
            except Exception:
                self._postmortem_lessons.discard(learn_key)
                raise
        if learn_key:
            self.position_intents().mark_event_booked(learn_key, position_identity(closed_position))

        post_mortem_result: Any | None = None
        if not learnable:
            self.logger.warning(
                "%s (%s) | %s %s",
                LESSON_SKIPPED_FILL_DIVERGENCE if divergent else LESSON_SKIPPED_NO_EVIDENCE,
                refusal_reason, closed_position.symbol, reason,
            )
        elif not entry_decision:
            self.logger.warning(
                "%s (no entry decision for this trade) | %s",
                LESSON_SKIPPED_NO_POST_MORTEM, closed_position.symbol,
            )
        elif not self.post_mortem_service:
            self.logger.warning(
                "%s (post-mortem service is not connected) | %s",
                LESSON_SKIPPED_NO_POST_MORTEM, closed_position.symbol,
            )
        else:
            try:
                post_mortem_result = await self.post_mortem_service.analyze_closed_trade(
                    closed_position=closed_position,
                    entry_decision=entry_decision,
                    exit_decision=decision,
                    trade_id=close_row_id,
                    pnl=pnl,
                    reason=reason,
                    stop_updates=self.persistence.get_stop_updates_for_position(
                        closed_position.entry_time,
                        decision.timestamp,
                        closed_position.symbol,
                    ),
                )
            except Exception:
                self.logger.warning("Post-mortem analysis failed", exc_info=True)
                post_mortem_result = None
            if post_mortem_result is None:
                self.logger.warning(
                    "%s (post-mortem returned no confirmed analysis) | %s %s",
                    LESSON_SKIPPED_NO_POST_MORTEM, closed_position.symbol, reason,
                )

        if lesson_ready:
            if post_mortem_result is not None:
                self.position_intents().record_pending_lesson(
                    learn_key,
                    self._pending_lesson_payload(
                        closed_position,
                        current_price,
                        reason,
                        entry_decision,
                        market_conditions,
                        evidence,
                        close_row_id,
                        postmortem_confirmed=True,
                        exit_time=decision.timestamp,
                    ),
                )
            else:
                self.position_intents().skip_pending_lesson(learn_key, "post-mortem not confirmed")

        try:
            try:
                self.statistics_service.recalculate(self.config.DEMO_QUOTE_CAPITAL)
            except Exception as e:  # noqa: BLE001
                self.logger.error("Error recalculating statistics: %s", e)
            if paper_close:
                await self.persistence.async_save_position(None, strict=True)
            else:
                await self.persistence.async_save_position(None)
            self.current_position = None

            if not learnable:
                self.logger.info(
                    "Brain NOT updated (%s) | %s", closed_position.symbol, reason
                )
            elif post_mortem_result is None:
                self.logger.info(
                    "Brain NOT updated: no confirmed post-mortem | %s %s",
                    closed_position.symbol, reason,
                )
            elif learn_key in self._learned_exit_events:
                self.logger.warning(
                    "%s (%s) | %s", LESSON_SKIPPED_ALREADY_LEARNED, learn_key,
                    closed_position.symbol,
                )
            else:
                self._learned_exit_events.add(learn_key)
                while len(self._learned_exit_events) > MAX_LEARNED_EXIT_EVENTS:
                    self._learned_exit_events.pop()
                try:
                    if self.dashboard_state:
                        await self.dashboard_state.mark_brain_rebuild_started(
                            f"Learning from closed {closed_position.direction} trade"
                        )
                    recorded = await asyncio.to_thread(
                        self.brain_service.update_from_closed_trade,
                        position=closed_position,
                        close_price=current_price,
                        close_reason=reason,
                        entry_decision=entry_decision,
                        market_conditions=market_conditions,
                        evidence=evidence,
                        exit_timestamp=decision.timestamp,
                    )
                except Exception as e:  # noqa: BLE001
                    self._learned_exit_events.discard(learn_key)
                    self.logger.error("Error updating trading brain: %s", e)
                    if self.dashboard_state:
                        await self.dashboard_state.mark_brain_rebuild_failed(
                            "Brain rebuild failed after trade close"
                        )
                else:
                    if not recorded:
                        self._learned_exit_events.discard(learn_key)
                        self.logger.warning(
                            "Brain NOT updated: the experience was not stored | %s %s",
                            closed_position.symbol, reason,
                        )
                        if self.dashboard_state:
                            await self.dashboard_state.mark_brain_rebuild_failed(
                                "Brain rebuild failed: the experience was not stored"
                            )
                    else:
                        if learn_key:
                            self.position_intents().mark_lesson_learned(learn_key)
                        if self.dashboard_state:
                            await self.dashboard_state.mark_brain_rebuild_completed(
                                "Brain state rebuilt from closed trade"
                            )
        finally:
            if lesson_ready:
                self._postmortem_lessons.discard(learn_key)

    async def process_analysis(
        self, analysis_result: dict, symbol: str, market_price: float | None = None
    ) -> TradeDecision | None:

        await self.retry_pending_lessons()
        try:
            analysis = analysis_result.get("analysis") or {}
            current_price = self._conditions.extract_price(analysis_result)

            if not analysis:
                self.logger.warning("No parsed analysis to process")
                return None

            if current_price is None or not math.isfinite(current_price) or current_price <= 0:
                self.logger.error("Invalid current_price extracted, cannot process trade")
                return None

            signal, confidence, stop_loss, take_profit, position_size, reasoning = \
                self.extractor.extract_trading_info(analysis)  # type: ignore

            self.logger.info("Extracted Signal: %s, Confidence: %s", signal, confidence)

            if not self.extractor.validate_signal(signal):  # type: ignore
                self.logger.warning("Invalid signal: %s", signal)
                return None

            market_conditions = self._conditions.extract_market_conditions(analysis_result)

            confluence_factors = self._conditions.extract_confluence_factors(analysis_result)

            if self.current_position:
                decay = self._time_decay_policy.evaluate(
                    self.current_position,
                    now=datetime.now(UTC),
                    timeframe_minutes=self._tf_minutes,
                    market_conditions=market_conditions,
                    breakeven_price=self._tightening_policy.breakeven_price(self.current_position),
                )
                if decay.force_close:
                    self.logger.warning("Time-decay close for %s: %s", symbol, decay.reason)
                    return await self._handle_existing_position(
                        "CLOSE", confidence, stop_loss, take_profit,
                        current_price, symbol, f"Bot time-decay exit — {decay.reason}",
                        market_conditions, market_price, paper_close_reason="time_decay",
                    )
                return await self._handle_existing_position(
                    signal, confidence, stop_loss, take_profit,
                    current_price, symbol, reasoning, market_conditions,
                    market_price,
                )

            if signal in ENTRY_SIGNALS:
                ev_kwargs = (
                    {"ev_scenarios": analysis_result["ev_scenarios"]}
                    if "ev_scenarios" in analysis_result
                    else {}
                )
                return await self._open_new_position(
                    signal, confidence, stop_loss, take_profit,
                    position_size, current_price, symbol, reasoning,
                    market_conditions, confluence_factors,
                    decision_hash=hash_decision(signal, symbol, analysis),
                    market_microstructure=analysis_result.get("market_microstructure"),
                    nearest_level_check=analysis.get("nearest_level_check"),
                    **ev_kwargs,
                )

            if reasoning:
                self.logger.info("No action taken. Signal: %s. Reasoning: %s", signal, reasoning)
            else:
                self.logger.info("No action taken. Signal: %s", signal)
            return None

        except Exception as e:  # noqa: BLE001
            self.logger.error("Error processing analysis: %s", e)
            return None


    @staticmethod
    def _format_age(total_seconds: float) -> str:

        if total_seconds < 3600:
            return f"{total_seconds / 60:.0f} minutes ago"
        if total_seconds < 172800:
            return f"{total_seconds / 3600:.1f} hours ago"
        return f"{total_seconds / 86400:.1f} days ago"

    def _get_last_closed_position_info(self) -> str | None:

        try:
            rows = self.persistence.sqlite_history.query(
                action=None,
                limit=1000,
                order="DESC",
            )
            for index, row in enumerate(rows):
                action = row.get("action", "")
                if action in ("CLOSE_LONG", "CLOSE_SHORT"):
                    direction = "LONG" if action == "CLOSE_LONG" else "SHORT"
                    ts_str = row.get("timestamp", "")
                    if not ts_str:
                        continue
                    try:
                        close_time = datetime.fromisoformat(ts_str)
                        if close_time.tzinfo is None:
                            close_time = close_time.replace(tzinfo=UTC)
                    except (ValueError, TypeError):
                        continue
                    now = datetime.now(UTC)
                    delta = now - close_time
                    time_ago = self._format_age(delta.total_seconds())
                    price = row.get("price")
                    priced = f" at ${FormatUtils.fmt_price(price)}" if isinstance(price, (int, float)) and price > 0 else ""
                    entry_action = "BUY" if action == "CLOSE_LONG" else "SELL"
                    entry_price = next(
                        (
                            entry_row.get("price")
                            for entry_row in rows[index + 1:]
                            if entry_row.get("action") == entry_action
                        ),
                        None,
                    )
                    entry = (
                        f", entry ${FormatUtils.fmt_price(entry_price)}"
                        if isinstance(entry_price, (int, float)) and entry_price > 0 else ""
                    )
                    return f"{direction}{entry}, closed {time_ago}{priced}"
            return None
        except Exception:  # noqa: BLE001
            return None

    def _last_action_outcome_lines(self, last_closed: str | None = None) -> list[str]:

        ledger = self.position_intents()
        position = self.current_position
        if position is not None:
            intent = ledger.latest_for_position(position_identity(position))
        else:
            recent = ledger.recent(1)
            intent = recent[0] if recent else None
        if intent is None:
            return []
        stamp = (intent.created_at or intent.updated_at or "")[:16].replace("T", " ")
        payload = intent.payload or {}
        paper = bool(getattr(self.config, "PAPER_MODE", False))
        rebooked_close = intent.action == "CLOSE" and intent.state == INTENT_CONFIRMED and payload.get("rebooked") is True
        if rebooked_close:
            provenance = " (provenance: operator reconstruction)"
        else:
            provenance = f" (evidence: {intent.evidence})" if intent.evidence else ""
        lines = ["", "### Last Action Outcome"]
        if paper:
            label = position.direction if position is not None and intent.action == "ENTRY" else intent.action
            refused = " — refused" if intent.state == INTENT_REFUSED else ""
            closed_note = f" — {last_closed}" if last_closed else ""
            lines.append(f"- {label} {intent.symbol} at {stamp} UTC{refused}{closed_note}")
        else:
            lines.append(f"- {intent.action} {intent.symbol} at {stamp} UTC — state: {intent.state}{provenance}")
        override = payload.get("bot_override")
        if isinstance(override, str) and override:
            lines.append(f"- Bot override — {override}.")
        if intent.detail and not (paper and intent.action != "CLOSE" and intent.state != INTENT_REFUSED):
            lines.append(f"- outcome detail: {intent.detail}")
        proposed_sl = payload.get("requested_stop_loss")
        if isinstance(proposed_sl, (int, float)):
            in_force = payload.get("old_stop_loss")
            in_force_text = f"${FormatUtils.fmt_price(in_force)}" if isinstance(in_force, (int, float)) else "unchanged"
            lines.append(
                f"- proposed stop loss ${FormatUtils.fmt_price(proposed_sl)} — stop loss in force stays {in_force_text}"
            )
        if rebooked_close:
            lines.append("- This close was rebooked from an operator reconstruction, not an executor-confirmed fill.")
        elif intent.state == INTENT_REFUSED:
            lines.append("- This command was refused; do not treat its requested levels as executed.")
        elif paper:
            pass
        elif intent.state == INTENT_CONFIRMED:
            lines.append("- Executor evidence confirms this command. This outcome supersedes earlier missing-confirmation alerts.")
        else:
            lines.append("- Execution is not confirmed. Local SL/TP values are a mirror, not proof of exchange protection.")
        return lines

    def get_position_context(self, current_price: float | None = None) -> str:

        capital = self.statistics_service.get_current_capital(self.config.DEMO_QUOTE_CAPITAL)
        currency = self.config.QUOTE_CURRENCY

        capital_header = [
            "## Capital Status",
            f"- Total Capital: ${capital:,.2f} {currency}",
            *self._loss_streak_guard_lines(),
        ]
        position_header = "## Current Position"
        allocated = (
            self.account.get_allocated_capital()
            if self.account is not None
            else self.current_position.quote_amount if self.current_position is not None else 0.0
        )

        if not self.current_position:
            if allocated > 0:
                allocation_pct = (allocated / capital) * 100 if capital > 0 else 0
                lines = capital_header + [
                    f"- Allocated: ${allocated:,.2f} ({allocation_pct:.1f}%)",
                    f"- Available: ${capital - allocated:,.2f} ({100 - allocation_pct:.1f}%)",
                    "",
                    position_header,
                    "- Status: None",
                ]
            else:
                lines = capital_header + [
                    f"- Available: ${capital:,.2f} (100%)",
                    "",
                    position_header,
                    "- Status: None",
                ]
            last_closed = self._get_last_closed_position_info()
            outcome = self._last_action_outcome_lines(last_closed)
            if outcome:
                lines.extend(outcome)
            elif last_closed:
                lines.extend(["", "### Last Action Outcome", f"- Last closed: {last_closed}"])
            return "\n".join(lines)

        pos = self.current_position
        now = datetime.now(UTC)
        entry_time = pos.entry_time
        if entry_time.tzinfo is None:
            entry_time = entry_time.replace(tzinfo=UTC)
        duration = now - entry_time
        hours = duration.total_seconds() / 3600
        available = capital - allocated
        allocation_pct = (allocated / capital) * 100 if capital > 0 else 0
        has_entry = math.isfinite(pos.entry_price) and pos.entry_price > 0
        has_sl = math.isfinite(pos.stop_loss) and pos.stop_loss > 0
        has_tp = math.isfinite(pos.take_profit) and pos.take_profit > 0
        has_size = math.isfinite(pos.size) and pos.size > 0

        lines = capital_header + [
            f"- Allocated: ${allocated:,.2f} ({allocation_pct:.1f}%)",
            f"- Available: ${available:,.2f} ({100 - allocation_pct:.1f}%)",
            "",
            position_header,
            f"- Direction: {pos.direction}",
            f"- Symbol: {pos.symbol}",
            f"- Entry Price: ${FormatUtils.fmt_price(pos.entry_price)}" if has_entry else "- Entry Price: N/A",
        ]
        if current_price is not None and (not math.isfinite(current_price) or current_price <= 0):
            current_price = None
        if current_price is not None:
            lines.append(f"- Position Snapshot Price (ticker; position metrics only): ${FormatUtils.fmt_price(current_price)}")
        lines.extend([
            f"- Stop Loss: ${FormatUtils.fmt_price(pos.stop_loss)}" if has_sl else "- Stop Loss: N/A",
            f"- Take Profit: ${FormatUtils.fmt_price(pos.take_profit)}" if has_tp else "- Take Profit: N/A",
            f"- Position Size: {pos.size_pct * 100:.2f}%",
            f"- Quantity: {pos.size:.6f}" if has_size else "- Quantity: N/A",
            f"- Entry {self._commission_text(pos.entry_fee)}",
            f"- Duration: {hours:.1f} hours",
            f"- Confidence: {pos.confidence}",
        ])
        decay = self._time_decay_policy.evaluate(
            pos,
            now=now,
            timeframe_minutes=self._tf_minutes,
            breakeven_price=self._tightening_policy.breakeven_price(pos),
        )
        lines.append(f"- Position Age: {decay.age_candles:.1f} candles ({hours:.1f} hours)")
        if decay.force_close:
            lines.append(
                "- Time Decay: force_close at the next analysis unless the live trend flipped in "
                "favor with ADX >= 25 and the stop already locks profit (the bot verifies it then)"
            )
        else:
            lines.append(f"- Time Decay: {decay.stage} — {decay.reason}")
        if current_price is not None and pos.direction in ("LONG", "SHORT"):
            side = 1 if pos.direction == "LONG" else -1
            if has_entry:
                pnl_pct = pos.calculate_pnl(current_price)
                pnl_quote = side * (current_price - pos.entry_price) * pos.size
                pnl_amount = f" (${pnl_quote:+,.2f} {currency})" if has_size and math.isfinite(pnl_quote) else ""
                if math.isfinite(pnl_pct):
                    lines.append(f"- Unrealized P&L at Position Snapshot Price: {pnl_pct:+.2f}%{pnl_amount}")
            for label, level, known, toward_level in (
                ("Remaining to TP", pos.take_profit, has_tp, side),
                ("To bot SL", pos.stop_loss, has_sl, -side),
            ):
                if not known:
                    continue
                price_move = level - current_price
                if toward_level * price_move <= 0:
                    lines.append(f"- {label}: reached or passed at snapshot; not a fill confirmation")
                    continue
                pnl_change = side * price_move * pos.size
                move = f"- {label}: {FormatUtils.fmt_price(price_move, signed=True)} {currency} price move"
                if has_size and math.isfinite(pnl_change):
                    move += f"; {pnl_change:+,.2f} {currency} gross P&L change"
                lines.append(move)

        reconciliation = self._last_reconciliation
        proof_state, proof_at, _proof_detail = LifecycleProjection.verification(
            reconcile_state=reconciliation.state if reconciliation is not None else None,
            checked_at=reconciliation.checked_at if reconciliation is not None else None,
            exchange_verified_at=(
                reconciliation.exchange_verified_at if reconciliation is not None else None
            ),
            last_reported_at=None,
            detail=reconciliation.detail if reconciliation is not None else None,
            now=now,
            max_age_seconds=None,
        )
        proof_age = LifecycleProjection.age_seconds(proof_at, now)
        if proof_age is None:
            age_text = ""
        elif proof_age < 90:
            age_text = f" (checked {proof_age:.0f}s ago)"
        elif proof_age < 5400:
            age_text = f" (checked {proof_age / 60:.0f}m ago)"
        else:
            age_text = f" (checked {proof_age / 3600:.1f}h ago)"
        if proof_state == VERIFICATION_EXCHANGE_VERIFIED:
            proof_suffix = " — protection active"
        elif proof_state == VERIFICATION_EXECUTOR_REPORTED:
            proof_suffix = " — NOT exchange-verified"
        else:
            proof_suffix = " — do not assume exchange protection"
        if not getattr(self.config, "PAPER_MODE", False):
            lines.append(
                f"- Execution proof: {LifecycleProjection.verification_label(proof_state)}"
                f"{age_text}{proof_suffix}"
            )

        brain_thresholds = self.brain_service.get_dynamic_thresholds()
        sentinel_sl = pos.stop_loss - 1e-8 if pos.direction == "SHORT" else pos.stop_loss + 1e-8
        sl_eval = self._tightening_policy.evaluate_update(
            position=pos,
            proposed_sl=sentinel_sl,
            current_price=current_price or 0.0,
            tf_minutes=self._tf_minutes,
            brain_thresholds=brain_thresholds,
        )
        effective_pct = sl_eval.effective_min_progress * 100
        progress_pct = sl_eval.price_progress * 100
        breakeven_pct = self._tightening_policy.breakeven_progress * 100
        if current_price is not None and has_entry and has_tp and math.isfinite(progress_pct):
            eligible = progress_pct >= effective_pct
            lines.extend([
                "",
                "## SL Tightening Policy",
                f"- Effective minimum progress: {effective_pct:.0f}% of entry-to-TP (source: {sl_eval.source})",
                f"- Current price progress: {progress_pct:.1f}%",
                f"- Tightening eligible: {'YES' if eligible else 'NO — wait until price progress reaches the minimum'}",
                (
                    f"- Noise buffer: ${FormatUtils.fmt_price(self._tightening_policy.entry_buffer(pos))} minimum distance "
                    "from entry for a tightening at breakeven or in profit"
                ),
            ])
            if breakeven_pct:
                floor_price = self._tightening_policy.breakeven_price(pos)
                floor_text = (
                    f"eligible at this snapshot for ${FormatUtils.fmt_price(floor_price)}; "
                    "the bot rechecks both conditions using a fresh price before deciding"
                    if self._tightening_policy.breakeven_floor(pos, current_price) is not None
                    else f"requires both {breakeven_pct:g}% progress and the Noise buffer "
                    f"between price and entry to move the stop to ${FormatUtils.fmt_price(floor_price)}"
                )
                lines.append(f"- Breakeven floor: {floor_text}")
            else:
                lines.append(
                    "- Breakeven floor: DISABLED (sl_breakeven_progress = 0); a stop already "
                    "at or beyond the entry is never widened back"
                )
        else:
            lines.extend([
                "",
                "## SL Tightening Policy",
                f"- Effective minimum progress: {effective_pct:.0f}% of entry-to-TP (source: {sl_eval.source})",
            ])

        lines.extend(self._last_action_outcome_lines())
        return "\n".join(lines)

    def _loss_streak_guard_lines(self) -> list[str]:

        lines = ["", "### Account-wide Loss-Streak Guard (shared account, current)"]
        policy = self.portfolio_risk_policy
        if policy is None:
            lines.append(
                "- State: UNAVAILABLE — portfolio guard is not configured for this deployment."
            )
            return lines
        try:
            state = policy.loss_streak_state(self.account, self.config)
        except Exception as e:  # noqa: BLE001
            self.logger.warning("Could not read current portfolio loss-streak guard: %s", e)
            lines.append(
                "- State: UNAVAILABLE — current shared-account guard state could not be read."
            )
            return lines
        if not state.available:
            lines.append(f"- State: UNAVAILABLE — {state.reason}.")
        elif state.active:
            latest = self._format_guard_time(state.latest_closed_at)
            expiry = self._format_guard_time(state.cooldown_expires_at)
            lines.append(
                f"- State: ACTIVE — {state.streak} consecutive losses (limit {state.limit}); "
                f"latest loss {latest}; cooldown {state.cooldown_hours:g}h ends {expiry}; "
                "new entries blocked; HOLD/CLOSE/UPDATE allowed."
            )
        elif state.limit <= 0 or state.cooldown_hours <= 0:
            lines.append(
                "- State: DISABLED — loss-streak guard disabled by config (limit/cooldown 0)."
            )
        else:
            latest = self._format_guard_time(state.latest_closed_at)
            lines.append(
                f"- State: CLEAR — {state.streak} consecutive losses (limit {state.limit}); "
                f"latest closed {latest}; no active cooldown."
            )
        lines.append(f"- Checked at: {self._format_guard_time(state.checked_at)}")
        return lines

    @staticmethod
    def _format_guard_time(value: datetime | None) -> str:

        if value is None:
            return "N/A"
        if value.tzinfo is None:
            value = value.replace(tzinfo=UTC)
        return value.astimezone(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")

    @staticmethod
    def _finite_number(value: Any) -> bool:

        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(float(value))
        )
