

import asyncio
import dataclasses
import math
from collections.abc import Callable
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from src.utils.format_utils import FormatUtils
from src.utils.indicator_classifier import build_exit_execution_context_from_config

if TYPE_CHECKING:
    from src.config.loader import Config

from .data_models import (
    TRADE_POLICY_VERSION,
    MarketConditions,
    Position,
    RiskAssessment,
    TradeDecision,
    entry_direction,
)
from .entry_ev import EntryEVError, EntryEVGate
from .executor_reconciliation import (
    BOT_POLICY_EVIDENCE,
    PositionIntent,
    position_identity,
)
from .exit_monitor import ExitMonitor
from .guards import GuardResult
from .lifecycle import (
    INTENT_ACTION_CLOSE,
    INTENT_ACTION_ENTRY,
    INTENT_ACTION_UPDATE,
    INTENT_LOCAL_ONLY,
    INTENT_PENDING,
    INTENT_REFUSED,
)
from .order_lifecycle import OrderIntent, OrderLifecycle
from .rr_policy import format_rr_floor, resolve_entry_rr_floor
from .stop_loss_tightening_policy import PROFIT_LOCK_TIERS
from .strategy_profile import StrategyProfilePolicy
from .threshold_defaults import apply_defaults

EV_SCENARIOS_UNSPECIFIED = object()


class PositionManagementMixin:
    logger: Any
    config: "Config"
    persistence: Any
    statistics_service: Any
    account: Any
    risk_manager: Any
    brain_service: Any
    guard_pipeline: Any
    portfolio_risk_policy: Any
    learned_rule_filter: Any
    _entry_ev_gate: EntryEVGate
    _strategy_profile_policy: StrategyProfilePolicy
    current_position: Position | None
    _executor_has_position: Any
    _executor_query_available: Callable[[], bool]
    register_position_intent: Callable[..., PositionIntent]
    _raise_unconfirmed_intent_alert: Callable[[str, str | None], None]
    _record_trade_decision: Any
    position_intents: Any
    intent_identity: Any
    close_position: Any
    book_executor_side_exit: Any
    _book_paper_exit: Any
    _paper_analysis_exit_reason: str | None = None
    _state_divergence: str | None
    _executor_side_exit_reason: str | None
    _rejected_intent_alert: str | None
    _tf_minutes: int
    _tightening_policy: Any
    _last_sl_tightening_evaluation: Any
    _last_floor_override: str | None
    _position_lock: Callable[[], asyncio.Lock]

    @staticmethod
    def _commission_text(fee: float | None, fee_source: str | None = None) -> str:

        if fee is None:
            return "Fee: unknown (no fill/order fee data — no rate was assumed)"
        origin = f" from {fee_source}" if fee_source else ""
        return f"Fee: ${fee:.4f}{origin}"

    def take_paper_analysis_exit_reason(self) -> str | None:
        reason = self._paper_analysis_exit_reason
        self._paper_analysis_exit_reason = None
        return reason

    def _paper_slippage_rate(self) -> float:
        raw = getattr(self.config, "SLIPPAGE_PERCENT", 0.0)
        if isinstance(raw, bool):
            return 0.0
        try:
            value = float(raw)
        except (TypeError, ValueError, OverflowError):
            return 0.0
        if not math.isfinite(value) or value <= 0:
            return 0.0
        return min(value, 0.99)

    def _paper_fill_price(self, price: float, direction: str, *, exiting: bool) -> float:
        rate = self._paper_slippage_rate()
        if rate <= 0 or not math.isfinite(price) or price <= 0:
            return price
        buying = (direction == "LONG") != exiting
        return price * (1.0 + rate) if buying else price * (1.0 - rate)

    def _paper_entry_risk(self, risk: RiskAssessment, direction: str) -> RiskAssessment:
        fill_price = self._paper_fill_price(risk.entry_price, direction, exiting=False)
        if fill_price == risk.entry_price or fill_price <= 0 or risk.quote_amount <= 0:
            return risk
        entry_price = fill_price
        quantity = risk.quote_amount / entry_price
        risk_distance = max(
            0.0,
            entry_price - risk.stop_loss if direction == "LONG"
            else risk.stop_loss - entry_price,
        )
        reward = max(
            0.0,
            risk.take_profit - entry_price if direction == "LONG"
            else entry_price - risk.take_profit,
        )
        return dataclasses.replace(
            risk, entry_price=entry_price, quantity=quantity,
            sl_distance_pct=risk_distance / entry_price, tp_distance_pct=reward / entry_price,
            rr_ratio=reward / risk_distance if risk_distance > 0 else risk.rr_ratio,
        )

    async def _handle_existing_position(
        self,
        signal: str,
        confidence: str,
        stop_loss: float | None,
        take_profit: float | None,
        current_price: float,
        symbol: str,
        reasoning: str,
        market_conditions: MarketConditions,
        market_price: float | None = None,
        paper_close_reason: str = "analysis_signal",
    ) -> TradeDecision | None:

        executor_pos_state = await self._executor_has_position(symbol)

        if self.current_position is None:
            self.logger.info("%s for %s skipped — the local position closed during verification.", signal, symbol)
            return None

        if signal == "CLOSE" or signal.startswith("CLOSE_"):
            if executor_pos_state is False:
                self.logger.warning(
                    "CLOSE signal for %s but executor confirmed no open position — "
                    "position was closed on exchange or rejected on entry. Booking the "
                    "exchange-side exit so trade history keeps a matching CLOSE row.",
                    symbol,
                )
                await self.book_executor_side_exit(
                    self.current_position, market_conditions, "CLOSE signal"
                )
                return None
            if executor_pos_state is None:
                self.logger.warning(
                    "CLOSE signal for %s skipped — failed to verify executor position state.",
                    symbol,
                )
                self._record_refused_command(
                    INTENT_ACTION_CLOSE,
                    reason=(
                        "the executor could not confirm whether the position is open, so the "
                        "CLOSE was not sent"
                    ),
                )
                return None

            self.logger.info("Closing position based on analysis signal...")
            if self._executor_query_available():
                close_order_id = f"close-{datetime.now(UTC).strftime('%Y%m%d%H%M%S%f')}"
                self.register_position_intent(
                    INTENT_ACTION_CLOSE,
                    symbol,
                    order_id=close_order_id,
                    position_id=position_identity(self.current_position),
                    detail=(
                        "CLOSE signal forwarded to the executor — the local position is NOT "
                        "closed until the executor confirms the fill (price AND quantity)"
                    ),
                )
                return TradeDecision(
                    timestamp=datetime.now(UTC),
                    symbol=symbol,
                    action="CLOSE",
                    confidence=confidence,
                    price=current_price,
                    fee=0.0,
                    reasoning=reasoning,
                    order_id=close_order_id,
                )
            if not self.config.EXECUTOR_API_ENABLED:
                if not ExitMonitor.valid_price(market_price):
                    self.logger.warning("Paper CLOSE for %s skipped — no fresh valid ticker price", symbol)
                    return None
                self._paper_analysis_exit_reason = await self._book_paper_exit(
                    paper_close_reason, market_price
                )
            return None

        old_sl = self.current_position.stop_loss
        old_tp = self.current_position.take_profit
        old_sl_source = self.current_position.sl_source
        old_tp_source = self.current_position.tp_source

        if executor_pos_state is False:
            self.logger.warning(
                "UPDATE for %s skipped — executor confirmed no open position. "
                "The position was closed on exchange or rejected on entry. Booking the "
                "exchange-side exit and clearing local ghost position state.",
                symbol,
            )
            await self.book_executor_side_exit(
                self.current_position, market_conditions, "Executor confirmed flat"
            )
            return None
        if executor_pos_state is None:
            self.logger.warning(
                "UPDATE for %s skipped — failed to verify executor position state.",
                symbol,
            )
            self._record_refused_command(
                INTENT_ACTION_UPDATE,
                reason=(
                    "the executor could not confirm whether the position is open, so the "
                    "UPDATE was not sent"
                ),
                requested_sl=stop_loss,
                requested_tp=take_profit,
                old_sl=old_sl,
                old_tp=old_tp,
            )
            return None

        self._last_sl_tightening_evaluation = None
        self._last_floor_override = None
        policy_price = market_price if market_price and market_price > 0 else current_price
        decision_price = market_price if market_price and market_price > 0 else None
        old_profit_lock_stamps = {
            event.get("timestamp")
            for event in self.current_position.profit_lock_events
            if isinstance(event, dict)
        }
        updated = await self._update_position_parameters(
            stop_loss, take_profit, policy_price, decision_price
        )

        if updated:
            if self.current_position is None:
                self.logger.info("UPDATE for %s skipped — the local position closed during the parameter update.", symbol)
                return None
            effective_sl = self.current_position.stop_loss
            effective_tp = self.current_position.take_profit
            floor_override = self._last_floor_override
            try:
                current_pnl = self.current_position.calculate_pnl(current_price)
                self.brain_service.track_position_update(
                    position=self.current_position,
                    old_sl=old_sl,
                    old_tp=old_tp,
                    new_sl=effective_sl if effective_sl is not None else old_sl,
                    new_tp=effective_tp if effective_tp is not None else old_tp,
                    current_price=current_price,
                    current_pnl_pct=current_pnl,
                    market_conditions=market_conditions,
                    tightening_evaluation=self._last_sl_tightening_evaluation,
                )
            except Exception as e:  # noqa: BLE001
                self.logger.warning("Failed to track position update: %s", e)

            update_order_id = f"update-{datetime.now(UTC).strftime('%Y%m%d%H%M%S%f')}"
            decision = TradeDecision(
                timestamp=datetime.now(UTC),
                symbol=symbol,
                action="UPDATE",
                confidence=confidence,
                price=current_price,
                stop_loss=effective_sl,
                take_profit=effective_tp,
                fee=0.0,
                reasoning=(
                    f"Bot policy override — {floor_override}."
                    if floor_override
                    else f"Updated position parameters. {reasoning}"
                ),
                order_id=update_order_id,
            )
            intent_payload = {
                "old_stop_loss": old_sl,
                "old_take_profit": old_tp,
                "new_stop_loss": self.current_position.stop_loss,
                "new_take_profit": self.current_position.take_profit,
                "old_sl_source": old_sl_source,
                "old_tp_source": old_tp_source,
                "new_sl_source": self.current_position.sl_source,
                "new_tp_source": self.current_position.tp_source,
            }
            added_profit_lock_stamps = [
                event["timestamp"]
                for event in self.current_position.profit_lock_events
                if isinstance(event, dict)
                and isinstance(event.get("timestamp"), str)
                and event["timestamp"] not in old_profit_lock_stamps
            ]
            if added_profit_lock_stamps:
                intent_payload["profit_lock_event_timestamps"] = added_profit_lock_stamps
            if floor_override:
                intent_payload["bot_override"] = floor_override
            self.register_position_intent(
                INTENT_ACTION_UPDATE,
                symbol,
                order_id=update_order_id,
                position_id=position_identity(self.current_position),
                state=INTENT_PENDING if self._executor_query_available() else INTENT_LOCAL_ONLY,
                detail=(
                    "UPDATE forwarded to the executor — local SL/TP is a mirror awaiting its "
                    "receipt, NOT a confirmed exchange change"
                ),
                payload=intent_payload,
            )
            await self._record_trade_decision(decision)
            tightening = self._last_sl_tightening_evaluation
            tightened = (
                f" (SL tightened at {tightening.price_progress:.1%} progress)"
                if tightening is not None else ""
            )
            self.logger.info(
                "UPDATE %s: SL %s → %s, TP %s → %s%s — awaiting executor confirmation",
                symbol,
                f"{old_sl:,.2f}" if old_sl is not None else "none",
                f"{effective_sl:,.2f}" if effective_sl is not None else "none",
                f"{old_tp:,.2f}" if old_tp is not None else "none",
                f"{effective_tp:,.2f}" if effective_tp is not None else "none",
                tightened,
            )
            return decision

        return None

    async def _store_guard_rejection(
        self,
        guard_result: Any,
        intent: OrderIntent,
        confidence: str,
        current_price: float,
        order_id: str,
    ) -> None:
        try:
            await asyncio.to_thread(
                self.brain_service.vector_memory.store_guard_rejection,
                guard_type=guard_result.guard_name,
                direction=intent.direction,
                confidence=confidence,
                reason=guard_result.reason,
                metadata={
                    **guard_result.metadata,
                    "symbol": intent.symbol,
                    "order_id": order_id,
                    "current_price": current_price,
                },
            )
        except Exception:
            self.logger.warning("Failed to store guard rejection", exc_info=True)

    async def _reject_intent(
        self, intent: OrderIntent, confidence: str, current_price: float, order_id: str
    ) -> TradeDecision | None:

        if self.guard_pipeline is None:
            intent.transition_to(OrderLifecycle.READY_FOR_REVIEW, reason="No guard pipeline configured")
            return None
        capital = self.statistics_service.get_current_capital(self.config.DEMO_QUOTE_CAPITAL)
        guard_results = self.guard_pipeline.evaluate(intent, capital=capital, config=self.config)
        failed = [result for result in guard_results if not result.passed]
        if not failed:
            intent.transition_to(OrderLifecycle.READY_FOR_REVIEW, reason="Passed guard pipeline")
            return None
        failure_reasons = "; ".join(f"{result.guard_name}: {result.reason}" for result in failed)
        intent.transition_to(OrderLifecycle.REJECTED, reason=failure_reasons)
        self.logger.warning("Order REJECTED by guard pipeline: %s", failure_reasons)
        for result in failed:
            await self._store_guard_rejection(result, intent, confidence, current_price, order_id)
        return TradeDecision(
            timestamp=datetime.now(UTC), symbol=intent.symbol,
            action="HOLD", confidence=confidence, price=current_price, fee=0.0,
            reasoning=f"Order {order_id} rejected by guard pipeline: {failure_reasons}",
        )

    async def _store_risk_frictions(
        self, risk, direction: str, confidence: str, current_price: float, min_rr_for_entry: float
    ) -> None:

        try:
            for friction in self.risk_manager.get_and_clear_frictions():
                await asyncio.to_thread(
                    self.brain_service.vector_memory.store_blocked_trade,
                    guard_type=friction.get("guard_type", "unknown"),
                    direction=friction.get("direction", direction),
                    confidence=confidence,
                    suggested_rr=risk.rr_ratio,
                    required_rr=min_rr_for_entry,
                    suggested_sl_pct=friction.get("suggested_sl_pct", risk.sl_distance_pct),
                    suggested_tp_pct=friction.get("suggested_tp_pct", risk.tp_distance_pct),
                    suggested_sl=friction.get("suggested_sl", risk.stop_loss),
                    suggested_tp=friction.get("suggested_tp", risk.take_profit),
                    current_price=current_price,
                    volatility_level=friction.get("volatility_level", risk.volatility_level),
                    reasoning_snippet=friction.get("detail", ""),
                    metadata={"friction": friction},
                )
        except Exception:
            self.logger.warning("Failed to store friction event from RiskManager", exc_info=True)

    def _resolve_min_rr_for_entry(
        self,
        brain_thresholds: dict[str, Any] | None = None,
    ) -> float:

        thresholds = (
            brain_thresholds
            if brain_thresholds is not None
            else self.brain_service.get_dynamic_thresholds()
        )
        return resolve_entry_rr_floor(self.config, thresholds)

    def _technical_min_sl_fraction(
        self, decision_price: float, market_microstructure: dict[str, Any] | None
    ) -> float | None:

        from src.managers.risk_manager import compute_technical_min_sl_fraction

        try:
            return compute_technical_min_sl_fraction(
                self.config, decision_price, market_microstructure
            )
        except Exception as exc:  # noqa: BLE001
            self.logger.warning("Technical SL minimum calculation failed: %s", exc)
            return None

    async def _check_technical_sl_min(
        self,
        risk,
        intent: OrderIntent,
        direction: str,
        confidence: str,
        current_price: float,
        reasoning: str,
        min_sl_fraction: float | None,
        min_rr_for_entry: float,
        atr: Any,
    ) -> TradeDecision | None:

        try:
            if isinstance(current_price, bool) or isinstance(atr, bool):
                raise TypeError
            decision_price = float(current_price)
            atr_distance = float(atr)
            if not math.isfinite(decision_price) or decision_price <= 0:
                raise ValueError
            if not math.isfinite(atr_distance) or atr_distance <= 0:
                raise ValueError
            actual_distance = abs(decision_price - risk.stop_loss)
            if not math.isfinite(actual_distance):
                raise ValueError
        except (TypeError, ValueError, OverflowError):
            reason = "initial SL minimum unavailable: ATR and decision price must be finite positive numbers"
            metadata = {
                "atr_unavailable": True,
                "atr": atr,
                "decision_price": current_price,
                "binding_minimum": "atr_unavailable",
            }
        else:
            if (
                min_sl_fraction is None
                or not math.isfinite(min_sl_fraction)
                or min_sl_fraction < 0
            ):
                reason = "initial SL minimum unavailable: technical minimum unavailable"
                metadata = {
                    "technical_min_unavailable": True,
                    "binding_minimum": "technical_unavailable",
                }
            else:
                technical_distance = min_sl_fraction * decision_price
                percent_distance = decision_price * 0.01
                required_distance = max(atr_distance, percent_distance, technical_distance)
                if required_distance == atr_distance:
                    binding_minimum = "atr"
                elif required_distance == percent_distance:
                    binding_minimum = "percent"
                else:
                    binding_minimum = "technical"
                metadata = {
                    "binding_minimum": binding_minimum,
                    "technical_min_sl_pct": min_sl_fraction,
                    "technical_min_sl_distance": technical_distance,
                    "atr": atr_distance,
                    "decision_price": decision_price,
                    "percent_min_sl_distance": percent_distance,
                    "required_sl_distance": required_distance,
                    "actual_sl_distance": actual_distance,
                    "required_sl_pct": required_distance / decision_price,
                }
                if actual_distance + decision_price * 1e-12 >= required_distance:
                    return None
                reason = (
                    f"SL distance {actual_distance:.4f} below initial SL minimum "
                    f"{required_distance:.4f} (1 ATR={atr_distance:.4f}, "
                    f"1% of decision price={percent_distance:.4f}, "
                    f"technical minimum={technical_distance:.4f}, "
                    f"binding minimum={binding_minimum})"
                )
        self.logger.warning(
            "REJECTED entry: %s. Signal: %s, Confidence: %s",
            reason, intent.signal, confidence,
        )
        try:
            await asyncio.to_thread(
                self.brain_service.vector_memory.store_blocked_trade,
                guard_type="sl_initial_min", direction=direction, confidence=confidence,
                suggested_rr=risk.rr_ratio, required_rr=min_rr_for_entry,
                suggested_sl_pct=risk.sl_distance_pct, suggested_tp_pct=risk.tp_distance_pct,
                suggested_sl=risk.stop_loss, suggested_tp=risk.take_profit,
                current_price=current_price, volatility_level=risk.volatility_level,
                reasoning_snippet=reason,
                metadata=metadata,
            )
        except Exception:
            self.logger.warning("Failed to store blocked trade event", exc_info=True)

        intent.transition_to(OrderLifecycle.REJECTED, reason=reason)
        detail = f" {reasoning[:150]}" if reasoning else ""
        return TradeDecision(
            timestamp=datetime.now(UTC), symbol=intent.symbol,
            action="HOLD", confidence=confidence, price=current_price, fee=0.0,
            reasoning=f"Entry blocked: {reason}.{detail}",
        )

    async def _check_entry_thresholds(
        self,
        risk,
        intent: OrderIntent,
        direction: str,
        signal: str,
        confidence: str,
        current_price: float,
        reasoning: str,
        min_rr_for_entry: float,
    ) -> TradeDecision | None:

        if risk.rr_ratio >= min_rr_for_entry:
            return None

        min_rr_text = format_rr_floor(min_rr_for_entry)
        self.logger.warning(
            "REJECTED entry: R/R %.2f below minimum %s. "
            "Trade has unfavorable risk/reward. Signal: %s, Confidence: %s",
            risk.rr_ratio, min_rr_text, signal, confidence,
        )
        try:
            await asyncio.to_thread(
                self.brain_service.vector_memory.store_blocked_trade,
                guard_type="rr_minimum", direction=direction, confidence=confidence,
                suggested_rr=risk.rr_ratio, required_rr=min_rr_for_entry,
                suggested_sl_pct=risk.sl_distance_pct, suggested_tp_pct=risk.tp_distance_pct,
                suggested_sl=risk.stop_loss, suggested_tp=risk.take_profit,
                current_price=current_price, volatility_level=risk.volatility_level,
                reasoning_snippet=reasoning or "",
            )
        except Exception:
            self.logger.warning("Failed to store blocked trade event", exc_info=True)

        intent.transition_to(OrderLifecycle.REJECTED, reason=f"R/R {risk.rr_ratio:.2f} below minimum")
        detail = f" {reasoning[:150]}" if reasoning else ""
        return TradeDecision(
            timestamp=datetime.now(UTC), symbol=intent.symbol,
            action="HOLD", confidence=confidence, price=current_price, fee=0.0,
            reasoning=f"Entry blocked: R/R {risk.rr_ratio:.2f} below minimum {min_rr_text}.{detail}",
        )

    def _diagnostic_entry_telemetry(
        self,
        market_conditions: MarketConditions,
        nearest_level_check: dict[str, Any] | None,
    ) -> dict[str, Any]:

        if not self._strategy_profile_policy.ev_diagnostic_only:
            return {}
        try:
            threshold = apply_defaults(
                self.brain_service.get_dynamic_thresholds()
            )["adx_strong_threshold"]
        except Exception:  # noqa: BLE001
            threshold = None
        mismatches = None
        if isinstance(nearest_level_check, dict):
            raw = nearest_level_check.get("mismatches")
            if isinstance(raw, list):
                mismatches = [
                    item for item in raw
                    if isinstance(item, dict) and item.get("origin") == "analysis"
                ]
        return {
            "transitional_di_inputs": {
                key: self._printed_float(getattr(market_conditions, key, None))
                for key in ("choppiness", "adx", "plus_di", "minus_di")
            } | {"adx_strong_threshold": self._finite_float(threshold)},
            "nearest_level_check": (
                {"mismatches": mismatches} if mismatches is not None else None
            ),
        }

    @staticmethod
    def _finite_float(value: Any) -> float | None:
        if value is None or isinstance(value, bool):
            return None
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        return number if math.isfinite(number) else None

    @classmethod
    def _printed_float(cls, value: Any) -> float | None:
        number = cls._finite_float(value)
        return round(number, 2) if number is not None else None

    async def _check_entry_ev(
        self,
        risk,
        intent: OrderIntent,
        direction: str,
        signal: str,
        confidence: str,
        current_price: float,
        reasoning: str,
        signal_stop_loss: float | None,
        signal_take_profit: float | None,
        ev_scenarios: Any,
        min_rr_for_entry: float,
        atr: float = 0.0,
    ) -> tuple[TradeDecision | None, dict[str, Any] | None]:

        if ev_scenarios is EV_SCENARIOS_UNSPECIFIED:
            return None, None
        paper_mode = bool(getattr(self.config, "PAPER_MODE", False))
        policy = self._strategy_profile_policy
        result = None
        diagnostics: dict[str, Any] | None = None
        try:
            p_win = self._entry_ev_gate.scenario_p_win(
                ev_scenarios,
                side=direction,
                stop_loss=signal_stop_loss,
                take_profit=signal_take_profit,
            )
            result = self._entry_ev_gate.evaluate(
                side=direction,
                p_win=p_win,
                entry_price=risk.entry_price,
                stop_loss=risk.stop_loss,
                take_profit=risk.take_profit,
                quote_amount=risk.quote_amount,
                fee_rate=float(self.config.TRANSACTION_FEE_PERCENT),
                slippage_rate=self._paper_slippage_rate(),
                entry_is_slipped=paper_mode,
            )
        except (EntryEVError, TypeError, ValueError) as exc:
            if policy.ev_diagnostic_only:
                self.logger.debug(
                    "EV diagnostic unavailable (%s): %s",
                    policy.name, exc,
                )
                return None, None
            reason = f"EV gate: {exc}"
        else:
            diagnostics = result.diagnostics(atr)
            if policy.ev_diagnostic_only:
                self.logger.debug(
                    "EV diagnostic (%s, not blocking): %s p_win=%.4f net_ev=$%.4f "
                    "p_be=%.4f margin_pp=%.2f gross_rr=%.4f net_rr=%.4f cost_atr=%s",
                    policy.name, direction, result.p_win, result.net_ev, result.p_be,
                    result.margin_pp, result.gross_rr, result.net_rr,
                    diagnostics["round_trip_cost_atr"],
                )
                return None, diagnostics
            if result.passes and (
                not paper_mode or self._entry_ev_gate.paper_margin_passes(result)
            ):
                self.logger.debug(
                    "EV gate passed: %s p_win=%.4f net_ev=$%.4f p_be=%.4f "
                    "margin_pp=%.2f gross_rr=%.4f net_rr=%.4f cost_atr=%s",
                    direction, result.p_win, result.net_ev, result.p_be,
                    result.margin_pp, result.gross_rr, result.net_rr,
                    diagnostics["round_trip_cost_atr"],
                )
                return None, diagnostics
            if result.passes:
                reason = "EV gate: forecast margin below the paper break-even buffer"
            else:
                reason = (
                    f"EV gate: net EV ${result.net_ev:.4f} <= 0 "
                    f"at p_win {result.p_win:.4f}"
                )

        self.logger.warning(
            "REJECTED entry: %s. Signal: %s, Confidence: %s",
            reason, signal, confidence,
        )
        metadata: dict[str, Any] = {"reason": reason}
        if result is not None and diagnostics is not None:
            metadata.update({
                "p_win": round(result.p_win, 4),
                "net_ev": round(result.net_ev, 4),
                "entry_price": result.entry_price,
                "entry_fee": round(result.entry_fee, 4),
                "exit_fee_win": round(result.exit_fee_win, 4),
                "exit_fee_loss": round(result.exit_fee_loss, 4),
                **diagnostics,
            })
        try:
            await asyncio.to_thread(
                self.brain_service.vector_memory.store_blocked_trade,
                guard_type="ev_gate", direction=direction, confidence=confidence,
                suggested_rr=risk.rr_ratio, required_rr=min_rr_for_entry,
                suggested_sl_pct=risk.sl_distance_pct, suggested_tp_pct=risk.tp_distance_pct,
                suggested_sl=risk.stop_loss, suggested_tp=risk.take_profit,
                current_price=current_price, volatility_level=risk.volatility_level,
                reasoning_snippet=reason, metadata=metadata,
            )
        except Exception:
            self.logger.warning("Failed to store blocked trade event", exc_info=True)

        intent.transition_to(OrderLifecycle.REJECTED, reason=reason)
        detail = f" {reasoning[:150]}" if reasoning else ""
        return TradeDecision(
            timestamp=datetime.now(UTC), symbol=intent.symbol,
            action="HOLD", confidence=confidence, price=current_price, fee=0.0,
            reasoning=f"Entry blocked: {reason}.{detail}",
        ), diagnostics

    async def _open_new_position(
        self,
        signal: str,
        confidence: str,
        stop_loss: float | None,
        take_profit: float | None,
        position_size: float | None,
        current_price: float,
        symbol: str,
        reasoning: str,
        market_conditions: MarketConditions,
        confluence_factors: tuple = (),
        decision_hash: str | None = None,
        market_microstructure: dict[str, Any] | None = None,
        ev_scenarios: Any = EV_SCENARIOS_UNSPECIFIED,
        nearest_level_check: dict[str, Any] | None = None,
    ) -> TradeDecision:

        if self.account is None:
            return await self._open_new_position_impl(
                signal, confidence, stop_loss, take_profit, position_size,
                current_price, symbol, reasoning, market_conditions,
                confluence_factors, decision_hash=decision_hash,
                market_microstructure=market_microstructure,
                ev_scenarios=ev_scenarios,
                nearest_level_check=nearest_level_check,
            )
        async with self.account.entry_lock:
            return await self._open_new_position_impl(
                signal, confidence, stop_loss, take_profit, position_size,
                current_price, symbol, reasoning, market_conditions,
                confluence_factors, decision_hash=decision_hash,
                market_microstructure=market_microstructure,
                ev_scenarios=ev_scenarios,
                nearest_level_check=nearest_level_check,
            )

    async def _open_new_position_impl(
        self,
        signal: str,
        confidence: str,
        stop_loss: float | None,
        take_profit: float | None,
        position_size: float | None,
        current_price: float,
        symbol: str,
        reasoning: str,
        market_conditions: MarketConditions,
        confluence_factors: tuple = (),
        decision_hash: str | None = None,
        market_microstructure: dict[str, Any] | None = None,
        ev_scenarios: Any = EV_SCENARIOS_UNSPECIFIED,
        nearest_level_check: dict[str, Any] | None = None,
    ) -> TradeDecision:

        direction = entry_direction(signal)
        order_id = f"order-{datetime.now(UTC).strftime('%Y%m%d%H%M%S%f')}"
        intent = OrderIntent(
            order_id=order_id, signal=signal, direction=direction, symbol=symbol,
            confidence=confidence, current_price=current_price,
            stop_loss=stop_loss, take_profit=take_profit,
            position_size=position_size, reasoning=reasoning,
            confluence_factors=confluence_factors, market_conditions=market_conditions,
        )
        self.logger.info("Order intent created: %s %s @ $%.2f (order_id=%s)", signal, symbol, current_price, order_id)

        rejected = await self._reject_intent(intent, confidence, current_price, order_id)
        if rejected is not None:
            return rejected

        capital = self.statistics_service.get_current_capital(self.config.DEMO_QUOTE_CAPITAL)
        risk = self.risk_manager.calculate_entry_parameters(
            signal=signal,
            current_price=current_price,
            capital=capital,
            confidence=confidence,
            stop_loss=stop_loss,
            take_profit=take_profit,
            position_size=position_size,
            market_conditions=market_conditions,
            choppiness=market_conditions.choppiness,
        )
        paper_mode = bool(getattr(self.config, "PAPER_MODE", False))
        if paper_mode:
            risk = self._paper_entry_risk(risk, direction)
        min_rr_for_entry = self._resolve_min_rr_for_entry()
        if self.portfolio_risk_policy is not None:
            portfolio_result = self.portfolio_risk_policy.check(
                intent, risk, self.account, self.config,
            )
            if not portfolio_result.passed:
                self.risk_manager.get_and_clear_frictions()
                await self._store_guard_rejection(
                    portfolio_result, intent, confidence, current_price, order_id,
                )
                self.logger.warning(
                    "Order REJECTED by portfolio policy: %s: %s",
                    portfolio_result.guard_name,
                    portfolio_result.reason,
                )
                intent.transition_to(OrderLifecycle.REJECTED, reason=portfolio_result.reason)
                return TradeDecision(
                    timestamp=datetime.now(UTC),
                    symbol=symbol,
                    action="HOLD",
                    confidence=confidence,
                    price=current_price,
                    fee=0.0,
                    reasoning=(
                        f"Entry blocked by {portfolio_result.guard_name}: "
                        f"{portfolio_result.reason}"
                    ),
                )
        shadow_rule_id: str | None = None
        if self.learned_rule_filter is not None and self.config is not None:
            enforcement = str(self.config.LEARNED_RULE_ENFORCEMENT).lower()
            if enforcement in ("shadow", "active"):
                try:
                    active_rules = self.brain_service.vector_memory.get_active_rules(n_results=None)
                    matched_rule = self.learned_rule_filter.find_match(
                        active_rules, market_conditions, direction, confidence,
                    )
                except Exception:
                    self.logger.warning("Learned rule filter could not read active rules", exc_info=True)
                    matched_rule = None
                if matched_rule is not None:
                    meta = matched_rule.get("metadata") or {}
                    rule_id = matched_rule.get("rule_id")
                    rule_text = str(matched_rule.get("text") or meta.get("recommended_adjustment") or "")
                    reason = f"Learned rule {rule_id}: {rule_text[:300]}"
                    if enforcement == "shadow":
                        shadow_rule_id = str(rule_id) if rule_id is not None else None
                        self.logger.warning("Learned rule shadow: would block %s: %s", direction, reason)
                    else:
                        self.risk_manager.get_and_clear_frictions()
                        rejection = GuardResult(
                            guard_name="learned_rule", passed=False, reason=reason,
                            metadata={"rule_id": rule_id, "rule_type": meta.get("rule_type")},
                        )
                        await self._store_guard_rejection(
                            rejection, intent, confidence, current_price, order_id,
                        )
                        self.logger.warning("Order REJECTED by learned rule: %s", reason)
                        intent.transition_to(OrderLifecycle.REJECTED, reason=reason)
                        return TradeDecision(
                            timestamp=datetime.now(UTC),
                            symbol=symbol,
                            action="HOLD",
                            confidence=confidence,
                            price=current_price,
                            fee=0.0,
                            reasoning=f"Entry blocked by learned rule: {reason}",
                        )
        await self._store_risk_frictions(risk, direction, confidence, current_price, min_rr_for_entry)

        min_sl_fraction = self._technical_min_sl_fraction(current_price, market_microstructure)
        blocked = await self._check_technical_sl_min(
            risk, intent, direction, confidence, current_price, reasoning,
            min_sl_fraction, min_rr_for_entry, market_conditions.atr,
        )
        if blocked is not None:
            return blocked

        blocked = await self._check_entry_thresholds(
            risk, intent, direction, signal, confidence, current_price, reasoning, min_rr_for_entry
        )
        if blocked is not None:
            return blocked

        blocked, ev_diagnostics = await self._check_entry_ev(
            risk, intent, direction, signal, confidence, current_price, reasoning,
            stop_loss, take_profit, ev_scenarios, min_rr_for_entry,
            market_conditions.atr,
        )
        if blocked is not None:
            return blocked

        if self.account is not None:
            available = self.account.get_available_capital()
            if available <= 0:
                self.logger.warning(
                    "Entry rejected: shared %s %s account has no available capital "
                    "(capital $%s, allocated $%s)",
                    self.account.exchange,
                    self.account.market_type,
                    f"{capital:,.2f}",
                    f"{self.account.get_allocated_capital():,.2f}",
                )
                intent.transition_to(
                    OrderLifecycle.REJECTED,
                    reason="shared account has no available capital",
                )
                return TradeDecision(
                    timestamp=datetime.now(UTC),
                    symbol=symbol,
                    action="HOLD",
                    confidence=confidence,
                    price=current_price,
                    fee=0.0,
                    reasoning=(
                        f"Entry blocked: shared account has no available capital "
                        f"(${self.account.get_available_capital():,.2f} available)."
                    ),
                )
            if risk.quote_amount > available:
                scale = available / risk.quote_amount
                self.logger.warning(
                    "Shared account capital clamp: $%.2f exceeds $%.2f available — "
                    "scaling size %.2f%% to %.2f%%",
                    risk.quote_amount,
                    available,
                    risk.size_pct * 100,
                    risk.size_pct * scale * 100,
                )
                risk = dataclasses.replace(
                    risk,
                    quantity=risk.quantity * scale,
                    size_pct=risk.size_pct * scale,
                    quote_amount=available,
                )

        quantity = risk.quantity
        size_pct = risk.size_pct
        quote_amount = risk.quote_amount
        entry_quality = {"source": "paper_simulation", "paper": True, "eligible": True} if paper_mode else None

        executor_max = float(self.config.EXECUTOR_MAX_POSITION_USDC or 0.0)
        notional = quantity * risk.entry_price
        if executor_max > 0 and notional > executor_max:
            scale = executor_max / notional
            self.logger.warning(
                "Executor notional clamp: $%.2f exceeds max $%.2f — "
                "scaling qty %.6f→%.6f, size %.2f%%→%.2f%%",
                notional, executor_max, quantity, quantity * scale,
                risk.size_pct * 100, risk.size_pct * scale * 100,
            )
            quantity *= scale
            size_pct *= scale
            quote_amount *= scale

        entry_price = risk.entry_price
        sl_distance_pct = risk.sl_distance_pct
        tp_distance_pct = risk.tp_distance_pct
        rr_ratio_at_entry = risk.rr_ratio

        entry_fee = quote_amount * self.config.TRANSACTION_FEE_PERCENT if paper_mode else None
        self.logger.info(
            "Position sizing: Capital=$%s, Size=%.2f%%, Allocation=$%s, Quantity=%.6f",
            f"{capital:,.2f}", size_pct * 100, f"{quote_amount:,.2f}", quantity,
        )
        self.logger.info(
            "Risk metrics: SL=%.2f%%, TP=%.2f%%, R/R=%.2f",
            sl_distance_pct * 100, tp_distance_pct * 100, rr_ratio_at_entry,
        )

        mc = market_conditions
        ec = build_exit_execution_context_from_config(self.config, self.config.TIMEFRAME)
        self.current_position = Position(
            entry_price=entry_price,
            stop_loss=risk.stop_loss,
            take_profit=risk.take_profit,
            size=quantity,
            entry_time=datetime.now(UTC),
            confidence=confidence,
            direction=direction,
            symbol=symbol,
            confluence_factors=confluence_factors,
            entry_fee=entry_fee,
            entry_execution_quality=entry_quality,
            quote_amount=quote_amount,
            size_pct=size_pct,
            atr_at_entry=mc.atr,
            atr_percentage_at_entry=mc.atr_percentage,
            conditions_at_entry=mc,
            volatility_level=risk.volatility_level,
            sl_distance_pct=sl_distance_pct,
            tp_distance_pct=tp_distance_pct,
            rr_ratio_at_entry=rr_ratio_at_entry,
            adx_at_entry=mc.adx,
            rsi_at_entry=mc.rsi,
            trend_direction_at_entry=mc.trend_direction,
            macd_signal_at_entry=mc.macd_signal,
            bb_position_at_entry=mc.bb_position,
            volume_state_at_entry=mc.volume_state,
            market_sentiment_at_entry=mc.market_sentiment,
            order_book_bias_at_entry=mc.order_book_bias,
            stop_loss_type_at_entry=ec.stop_loss_type,
            stop_loss_check_interval_at_entry=ec.stop_loss_check_interval,
            take_profit_type_at_entry=ec.take_profit_type,
            take_profit_check_interval_at_entry=ec.take_profit_check_interval,
            max_drawdown_pct=0.0,
            max_profit_pct=0.0,
            regime_profile=risk.regime_profile,
            paper=paper_mode,
            policy_version=TRADE_POLICY_VERSION,
            entry_source="model",
            sl_source=risk.sl_source,
            tp_source=risk.tp_source,
            model_stop_loss=risk.model_stop_loss,
            model_take_profit=risk.model_take_profit,
            initial_stop_loss=risk.stop_loss,
            initial_take_profit=risk.take_profit,
            shadow_rule_id=shadow_rule_id,
        )

        await self.persistence.async_save_position(self.current_position)
        self.logger.info(
            "Opened %s position @ $%s (SL: $%s, TP: $%s, Qty: %.6f, %s)",
            direction, FormatUtils.fmt_price(entry_price), FormatUtils.fmt_price(risk.stop_loss),
            FormatUtils.fmt_price(risk.take_profit), quantity, self._commission_text(entry_fee),
        )
        intent.transition_to(
            OrderLifecycle.READY_FOR_REVIEW,
            reason="Intent persisted; execution awaits executor evidence",
        )

        decision = TradeDecision(
            timestamp=datetime.now(UTC),
            symbol=symbol,
            action=signal,
            confidence=confidence,
            price=entry_price,
            stop_loss=risk.stop_loss,
            take_profit=risk.take_profit,
            position_size=size_pct,
            quote_amount=quote_amount,
            quantity=quantity,
            fee=entry_fee,
            execution_quality=entry_quality,
            reasoning=reasoning,
            indicators_json={
                "adx_at_entry": mc.adx,
                "rsi_at_entry": mc.rsi,
                "volatility_level": risk.volatility_level,
                "macd_signal_at_entry": mc.macd_signal,
                "bb_position_at_entry": mc.bb_position,
                "volume_state_at_entry": mc.volume_state,
                "market_sentiment_at_entry": mc.market_sentiment,
                "order_book_bias_at_entry": mc.order_book_bias,
                "sl_distance_pct": sl_distance_pct,
                "tp_distance_pct": tp_distance_pct,
                "rr_ratio_at_entry": rr_ratio_at_entry,
                "trend_direction_at_entry": mc.trend_direction,
                **(ev_diagnostics or {}),
                **(self._diagnostic_entry_telemetry(mc, nearest_level_check) if paper_mode else {}),
            },
            order_id=order_id,
        )
        self.register_position_intent(
            INTENT_ACTION_ENTRY,
            symbol,
            order_id=order_id,
            decision_hash=decision_hash,
            position_id=position_identity(self.current_position),
            state=INTENT_PENDING if self._executor_query_available() else INTENT_LOCAL_ONLY,
            payload={"entry_history_time": decision.timestamp.isoformat()},
            detail=(
                "entry forwarded to the executor — awaiting its receipt; local position is "
                "bookkeeping, NOT a confirmed execution"
                if self._executor_query_available()
                else "executor integration disabled — no command sent, local bookkeeping only"
            ),
        )
        await self._record_trade_decision(decision)
        return decision

    def _record_refused_command(
        self,
        action: str,
        *,
        reason: str,
        requested_sl: float | None = None,
        requested_tp: float | None = None,
        old_sl: float | None = None,
        old_tp: float | None = None,
        sent_instead: float | None = None,
    ) -> None:

        position = self.current_position
        if position is None:
            return
        attempt = f"{action.lower()}-refused-{datetime.now(UTC).strftime('%Y%m%d%H%M%S%f')}"
        payload = {
            "old_stop_loss": old_sl,
            "old_take_profit": old_tp,
            "requested_stop_loss": requested_sl,
            "requested_take_profit": requested_tp,
        }
        if sent_instead is not None:
            payload["sent_stop_loss"] = sent_instead
        self.position_intents().record(
            action,
            position.symbol,
            key=self.intent_identity(action, position.symbol, order_id=attempt),
            position_id=position_identity(position),
            state=INTENT_REFUSED,
            evidence=BOT_POLICY_EVIDENCE,
            detail=reason,
            payload=payload,
        )
        if sent_instead is not None:
            consequence = (
                f"the bot's breakeven floor sent its own UPDATE with the stop at "
                f"${sent_instead:,.2f} instead of the analysis level"
            )
        elif requested_sl is not None:
            old_text = f"${old_sl:,.2f}" if old_sl is not None else "unchanged"
            consequence = (
                f"stop loss stays at {old_text} (the analysis asked for ${requested_sl:,.2f}) "
                f"and NOTHING was sent to the executor"
            )
        else:
            consequence = "NOTHING was sent to the executor and the position is unchanged"
        self._rejected_intent_alert = (
            f"{action} {position.symbol} was refused by the bot's own policy "
            f"({reason}) — {consequence}."
        )
        self.logger.warning("Recorded the refused %s as a position intent: %s", action, reason)

    def _stop_is_tighter(self, candidate: float, reference: float) -> bool:

        position = self.current_position
        if position is None:
            return False
        return candidate < reference if position.direction == "SHORT" else candidate > reference

    def _stop_floor(self, current_price: float | None) -> tuple[float | None, str | None]:

        position = self.current_position
        if position is None:
            return None, None
        candidates = []
        breakeven = self._tightening_policy.breakeven_floor(position, current_price)
        if breakeven is not None and self._stop_is_tighter(breakeven, position.stop_loss):
            candidates.append((breakeven, "breakeven"))
        profit_lock = self._tightening_policy.profit_lock_floor(position, current_price)
        if profit_lock is not None and self._stop_is_tighter(profit_lock, position.stop_loss):
            candidates.append((profit_lock, "profit_lock"))
        if not candidates:
            return None, None
        if position.direction == "SHORT":
            return min(candidates, key=lambda item: item[0])
        return max(candidates, key=lambda item: item[0])

    @staticmethod
    def _profit_lock_event(
        position: Position,
        old_sl: float,
        new_sl: float,
        peak_profit_pct: float,
    ) -> dict[str, Any] | None:
        risk_fraction = position.sl_distance_pct
        if isinstance(risk_fraction, bool) or not isinstance(risk_fraction, (int, float)):
            return None
        if not math.isfinite(risk_fraction) or risk_fraction <= 0:
            return None
        if isinstance(peak_profit_pct, bool) or not isinstance(peak_profit_pct, (int, float)):
            return None
        if not math.isfinite(peak_profit_pct) or peak_profit_pct <= 0:
            return None
        r_multiple = peak_profit_pct / (float(risk_fraction) * 100.0)
        tier = next(
            ((multiple, fraction) for multiple, fraction in PROFIT_LOCK_TIERS if r_multiple >= multiple),
            None,
        )
        if tier is None:
            return None
        previous = position.profit_lock_events[-1] if position.profit_lock_events else None
        if isinstance(previous, dict) and previous.get("tier") == tier[0]:
            return None
        return {
            "timestamp": datetime.now(UTC).isoformat(),
            "old_sl": old_sl,
            "new_sl": new_sl,
            "sl_change": new_sl - old_sl,
            "tier": tier[0],
            "fraction": tier[1],
            "r_multiple": r_multiple,
            "peak_profit_pct": peak_profit_pct,
        }

    def _floor_override_reason(
        self,
        requested_sl: float | None,
        prior_sl: float,
        floor_sl: float,
        gate_reason: str | None = None,
        floor_kind: str = "breakeven",
    ) -> str:

        share = f"{self._tightening_policy.breakeven_progress * 100:g}%"
        if requested_sl is None or requested_sl == prior_sl:
            what = "the analysis did not request a tighter stop"
        elif gate_reason is None:
            what = f"the analysis proposed ${requested_sl:,.2f} on the losing side of the breakeven floor"
        else:
            what = f"the analysis proposed ${requested_sl:,.2f}, which the tightening policy refused"
        suffix = f" ({gate_reason})" if gate_reason else ""
        if floor_kind == "profit_lock":
            return (
                f"{what}; the bot's profit lock moved the stop from ${prior_sl:,.2f} to "
                f"${floor_sl:,.2f}, protecting a deterministic share of peak profit "
                f"measured from initial risk{suffix}"
            )
        if what.endswith("on the losing side of the breakeven floor"):
            return (
                f"{what}; the bot's breakeven floor clamped it to ${floor_sl:,.2f} "
                f"(the stop in force was ${prior_sl:,.2f}) because price covered the configured "
                f"{share} of the entry-to-TP distance{suffix}"
            )
        return (
            f"{what}; the bot's breakeven floor moved the stop from ${prior_sl:,.2f} to the "
            f"breakeven ${floor_sl:,.2f} because price covered the configured {share} of the "
            f"entry-to-TP distance{suffix}"
        )

    async def revert_unforwarded_update(self, *, order_id: str | None, reason: str) -> None:

        ledger = self.position_intents()
        intent = ledger.get_by_order(order_id)
        if intent is None or intent.action != INTENT_ACTION_UPDATE:
            self.logger.warning(
                "Not reverting the discarded UPDATE: no UPDATE intent for order %s — %s",
                order_id, reason,
            )
            return
        async with self._position_lock():
            ledger.refuse_locally(
                intent.key,
                detail=f"the UPDATE was discarded before forwarding — {reason}",
            )
            position = self.current_position
            if position is None or position_identity(position) != intent.position_id:
                self.logger.info(
                    "Not reverting the discarded UPDATE %s: the position changed — %s",
                    intent.key, reason,
                )
                return
            payload = intent.payload or {}
            applied = (payload.get("new_stop_loss"), payload.get("new_take_profit"))
            previous = (payload.get("old_stop_loss"), payload.get("old_take_profit"))
            if (position.stop_loss, position.take_profit) != applied:
                self.logger.info(
                    "Not reverting the discarded UPDATE %s: the local protection already moved "
                    "(SL=%s TP=%s) — %s",
                    intent.key, position.stop_loss, position.take_profit, reason,
                )
                return
            if previous[0] is None or previous[1] is None:
                self.logger.warning(
                    "Not reverting the discarded UPDATE %s: its payload carries no previous "
                    "levels — %s",
                    intent.key, reason,
                )
                return
            self.current_position = dataclasses.replace(
                position,
                stop_loss=previous[0],
                take_profit=previous[1],
                sl_source=(
                    payload.get("old_sl_source")
                    if isinstance(payload.get("old_sl_source"), str)
                    else position.sl_source
                ),
                tp_source=(
                    payload.get("old_tp_source")
                    if isinstance(payload.get("old_tp_source"), str)
                    else position.tp_source
                ),
            )
            await self.persistence.async_save_position(self.current_position)
            self._last_floor_override = None
            self.logger.warning(
                "Local protection mirror restored to SL=%s TP=%s — %s",
                previous[0], previous[1], reason,
            )

    async def _update_position_parameters(
        self,
        stop_loss: float | None,
        take_profit: float | None,
        current_price: float | None = None,
        decision_price: float | None = None,
    ) -> bool:

        if not self.current_position:
            return False

        position = self.current_position
        updated = False
        new_sl = position.stop_loss
        new_tp = position.take_profit
        new_sl_source = position.sl_source
        new_tp_source = position.tp_source
        profit_lock_events = list(position.profit_lock_events)
        peak_profit_pct = position.max_profit_pct
        if decision_price and decision_price > 0:
            current_pct = position.calculate_pnl(decision_price)
            if math.isfinite(current_pct) and current_pct > peak_profit_pct:
                peak_profit_pct = current_pct

        direction = self.current_position.direction
        entry_price = self.current_position.entry_price

        if take_profit and take_profit != new_tp and (
            take_profit <= entry_price if direction == "LONG" else take_profit >= entry_price
        ):
            self.logger.warning(
                "REJECTED TP on the wrong side of the %s entry: requested $%.2f (entry $%.2f)",
                direction, take_profit, entry_price,
            )
            self._record_refused_command(
                INTENT_ACTION_UPDATE,
                reason=(
                    f"take profit {take_profit} is not beyond the {direction} entry {entry_price}"
                ),
                requested_tp=take_profit,
                old_sl=new_sl,
                old_tp=new_tp,
            )
            take_profit = None

        if take_profit and current_price and (
            take_profit <= current_price if direction == "LONG" else take_profit >= current_price
        ):
            self.logger.warning(
                "REJECTED TP on the wrong side of the %s live price: requested $%.2f (price %.2f)",
                direction, take_profit, current_price,
            )
            self._record_refused_command(
                INTENT_ACTION_UPDATE,
                reason=(
                    f"{direction} take profit {take_profit} is not beyond the "
                    f"live price {current_price}"
                ),
                requested_tp=take_profit,
                old_sl=new_sl,
                old_tp=new_tp,
            )
            take_profit = None

        if stop_loss and current_price and (
            stop_loss >= current_price if direction == "LONG" else stop_loss <= current_price
        ):
            self.logger.warning(
                "REJECTED SL on the wrong side of the %s live price: requested $%s (price $%s)",
                direction, FormatUtils.fmt_price(stop_loss), FormatUtils.fmt_price(current_price),
            )
            self._record_refused_command(
                INTENT_ACTION_UPDATE,
                reason=(
                    f"{direction} stop loss {stop_loss} is not on the protected side of the "
                    f"live price {current_price}"
                ),
                requested_sl=stop_loss,
                old_sl=new_sl,
                old_tp=new_tp,
            )
            stop_loss = None

        requested_sl = stop_loss
        floor_sl, floor_kind = self._stop_floor(decision_price)

        if floor_sl is not None and (
            requested_sl is None or not self._stop_is_tighter(requested_sl, floor_sl)
        ):
            prior_sl = self.current_position.stop_loss
            self._last_floor_override = self._floor_override_reason(
                requested_sl, prior_sl, floor_sl, floor_kind=floor_kind or "breakeven"
            )
            self.logger.info(
                "Automatic stop floor (%s): SL %s → %s",
                floor_kind, f"{prior_sl:,.2f}", f"{floor_sl:,.2f}",
            )
            new_sl = floor_sl
            new_sl_source = "policy"
            if floor_kind == "profit_lock":
                event = self._profit_lock_event(position, prior_sl, floor_sl, peak_profit_pct)
                if event is not None:
                    profit_lock_events.append(event)
            updated = True
        elif stop_loss and stop_loss != self.current_position.stop_loss:
            old_sl = self.current_position.stop_loss
            brain_thresholds = self.brain_service.get_dynamic_thresholds()

            evaluation = self._tightening_policy.evaluate_update(
                position=self.current_position,
                proposed_sl=stop_loss,
                current_price=current_price or 0.0,
                tf_minutes=self._tf_minutes,
                brain_thresholds=brain_thresholds,
            )

            if evaluation.is_tightening:
                if not evaluation.allowed:
                    self.logger.info(
                        "REJECTED premature SL tightening: %s. "
                        "Keeping SL at $%s (AI requested $%s)",
                        evaluation.reason,
                        f"{old_sl:,.2f}",
                        f"{stop_loss:,.2f}",
                    )
                    self._record_refused_command(
                        INTENT_ACTION_UPDATE,
                        reason=evaluation.reason,
                        requested_sl=stop_loss,
                        requested_tp=take_profit,
                        old_sl=old_sl,
                        old_tp=self.current_position.take_profit,
                        sent_instead=floor_sl,
                    )
                    try:
                        pos = self.current_position
                        await asyncio.to_thread(
                            self.brain_service.vector_memory.store_blocked_trade,
                            guard_type="sl_tightening",
                            direction=direction,
                            confidence=pos.confidence,
                            suggested_rr=pos.rr_ratio_at_entry,
                            required_rr=self._resolve_min_rr_for_entry(brain_thresholds=brain_thresholds),
                            suggested_sl_pct=(
                                abs(stop_loss - pos.entry_price) / pos.entry_price
                                if pos.entry_price else 0.0
                            ),
                            suggested_tp_pct=pos.tp_distance_pct,
                            suggested_sl=stop_loss,
                            suggested_tp=pos.take_profit,
                            current_price=current_price or 0.0,
                            volatility_level=pos.volatility_level,
                            reasoning_snippet=evaluation.reason,
                            metadata={
                                "price_progress": evaluation.price_progress,
                                "effective_min_progress": evaluation.effective_min_progress,
                                "base_min_progress": evaluation.base_min_progress,
                                "policy_source": evaluation.source,
                                "tf_minutes": self._tf_minutes,
                                "position_entry_timestamp": pos.entry_time.isoformat(),
                                "position_entry_trade_id": f"trade_{pos.entry_time.isoformat()}",
                                "position_id": f"{pos.symbol}|{pos.entry_time.isoformat()}",
                            },
                        )
                    except Exception:
                        self.logger.warning("Failed to store sl_tightening blocked event", exc_info=True)
                    if floor_sl is not None:
                        self._last_floor_override = self._floor_override_reason(
                            requested_sl, old_sl, floor_sl, evaluation.reason,
                            floor_kind=floor_kind or "breakeven",
                        )
                        new_sl = floor_sl
                        new_sl_source = "policy"
                        if floor_kind == "profit_lock":
                            event = self._profit_lock_event(position, old_sl, floor_sl, peak_profit_pct)
                            if event is not None:
                                profit_lock_events.append(event)
                        updated = True
                else:
                    new_sl = stop_loss
                    new_sl_source = "model"
                    self._last_sl_tightening_evaluation = evaluation
                    updated = True
            else:
                entry_price = self.current_position.entry_price
                original_sl_distance = abs(entry_price - old_sl)
                proposed_sl_distance = abs(entry_price - stop_loss)
                max_allowed_distance = original_sl_distance * 1.5
                protected = (
                    old_sl <= entry_price if direction == "SHORT" else old_sl >= entry_price
                )

                if protected:
                    self.logger.warning(
                        "REJECTED SL widening: the stop at $%.2f is already at or beyond the "
                        "entry $%.2f and is never widened back (AI requested $%.2f)",
                        old_sl, entry_price, stop_loss,
                    )
                    self._record_refused_command(
                        INTENT_ACTION_UPDATE,
                        reason=(
                            f"the stop loss {old_sl} is already at or beyond the entry "
                            f"{entry_price} and a protected stop is never widened back"
                        ),
                        requested_sl=stop_loss,
                        requested_tp=take_profit,
                        old_sl=old_sl,
                        old_tp=self.current_position.take_profit,
                    )
                elif (
                    original_sl_distance > 0
                    and proposed_sl_distance > max_allowed_distance
                ):
                    self.logger.warning(
                        "REJECTED SL widening: proposed distance %.2f%% exceeds "
                        "150%% of original %.2f%%. Keeping SL at $%.2f "
                        "(AI requested $%.2f)",
                        proposed_sl_distance / entry_price * 100,
                        original_sl_distance / entry_price * 100,
                        old_sl,
                        stop_loss,
                    )
                    self._record_refused_command(
                        INTENT_ACTION_UPDATE,
                        reason=(
                            f"widening the stop loss to "
                            f"{proposed_sl_distance / entry_price * 100:.2f}% from entry exceeds "
                            f"150% of the original {original_sl_distance / entry_price * 100:.2f}% "
                            f"distance"
                        ),
                        requested_sl=stop_loss,
                        requested_tp=take_profit,
                        old_sl=old_sl,
                        old_tp=self.current_position.take_profit,
                    )
                else:
                    if direction == "LONG" and stop_loss < old_sl:
                        self.logger.info(
                            "AI Widening Stop Loss for LONG: $%s -> $%s "
                            "(Risk Increased)",
                            FormatUtils.fmt_price(old_sl), FormatUtils.fmt_price(stop_loss),
                        )
                    elif direction == "SHORT" and stop_loss > old_sl:
                        self.logger.info(
                            "AI Widening Stop Loss for SHORT: $%s -> $%s "
                            "(Risk Increased)",
                            FormatUtils.fmt_price(old_sl), FormatUtils.fmt_price(stop_loss),
                        )
                    else:
                        self.logger.info(
                            "Updated Stop Loss: $%s", FormatUtils.fmt_price(stop_loss),
                        )
                    new_sl = stop_loss
                    new_sl_source = "model"
                    updated = True

        if take_profit and take_profit != self.current_position.take_profit:
            new_tp = take_profit
            new_tp_source = "model"
            self.logger.info("Updated Take Profit: $%s", FormatUtils.fmt_price(take_profit))
            updated = True

        if updated:
            self.current_position = dataclasses.replace(
                self.current_position,
                stop_loss=new_sl,
                take_profit=new_tp,
                sl_source=new_sl_source,
                tp_source=new_tp_source,
                profit_lock_events=profit_lock_events,
            )
            await self.persistence.async_save_position(self.current_position)

        return updated
