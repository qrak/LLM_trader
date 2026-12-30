

import asyncio
import math
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

from .data_models import LocalExitRequest
from .executor_reconciliation import LocalPositionReconciliation
from .exit_monitor import ExitMonitor
from .lifecycle import (
    RECONCILE_EXIT_BOOKED,
    RECONCILE_OPEN_EXECUTOR_REPORTED,
    LifecycleProjection,
)

if TYPE_CHECKING:
    from src.platforms.binance_trade_stream import MarketPrint

    from .trading_strategy import TradingStrategy

DEFAULT_RECONCILE_INTERVAL_SECONDS = 120.0
VERIFICATION_FRESHNESS_FACTOR = 2.0
DEFAULT_REFERENCE_CHECK_SECONDS = 10.0
REFERENCE_FORWARD_RETRY_SECONDS = 60.0
REFERENCE_MISSING_ALERT_SECONDS = 300.0
STREAM_PRICE_MAX_AGE_SECONDS = 15.0
HARD_EXIT_MISSING_PRICE_RETRY_SECONDS = 5.0


class PositionStatusMonitor:
    @staticmethod
    def _always_manages_exits() -> bool:

        return True

    @staticmethod
    def _never_checks_reference() -> bool:

        return False

    def __init__(
        self,
        logger: Any,
        config: Any,
        persistence: Any,
        trading_strategy: "TradingStrategy",
        exit_monitor: ExitMonitor,
        notifier: Any,
        active_tasks: set[asyncio.Task],
        is_running: Callable[[], bool],
        fetch_current_ticker: Callable[[], Awaitable[dict[str, Any] | None]],
        interruptible_sleep: Callable[..., Awaitable[Any]],
        get_symbol: Callable[[], str | None],
        manages_exits: Callable[[], bool] | None = None,
        reconcile_position: Callable[[], Awaitable[LocalPositionReconciliation]] | None = None,
        reconcile_interval_seconds: float = DEFAULT_RECONCILE_INTERVAL_SECONDS,
        stream_price_max_age_seconds: float = STREAM_PRICE_MAX_AGE_SECONDS,
        reference_exits_enabled: Callable[[], bool] | None = None,
        reference_exit_check_seconds: float = DEFAULT_REFERENCE_CHECK_SECONDS,
        forward_local_close: Callable[[], Awaitable[Any]] | None = None,
        reference_take_profit_price: Callable[[], Awaitable[float | None]] | None = None,
        latest_market_print: Callable[[], "MarketPrint | None"] | None = None,
        on_position_closed: Callable[[], Awaitable[None]] | None = None,
        forward_local_update: Callable[[], Awaitable[Any]] | None = None,
    ) -> None:
        self.logger = logger
        self.config = config
        self.persistence = persistence
        self.trading_strategy = trading_strategy
        self.exit_monitor = exit_monitor
        self.notifier = notifier
        self.active_tasks = active_tasks
        self.is_running = is_running
        self.fetch_current_ticker = fetch_current_ticker
        self.interruptible_sleep = interruptible_sleep
        self.get_symbol = get_symbol
        self.manages_exits = manages_exits if manages_exits is not None else self._always_manages_exits
        self.reconcile_position = reconcile_position
        self.reconcile_interval_seconds = float(reconcile_interval_seconds)
        self.stream_price_max_age_seconds = float(stream_price_max_age_seconds)
        self.reference_exits_enabled = (
            reference_exits_enabled if reference_exits_enabled is not None else self._never_checks_reference
        )
        self.reference_exit_check_seconds = max(0.0, float(reference_exit_check_seconds))
        self.forward_local_close = forward_local_close
        self.reference_take_profit_price = reference_take_profit_price
        self.latest_market_print = latest_market_print
        self.on_position_closed = on_position_closed
        self.forward_local_update = forward_local_update
        self._task: asyncio.Task | None = None
        self._position_close_lock = asyncio.Lock()
        self._last_reconcile_at: datetime | None = None
        self._last_reconcile_outcome: LocalPositionReconciliation | None = None
        self._last_executor_reported_open_at: datetime | None = None
        self._last_reference_check_at: datetime | None = None
        self._last_reference_forward_at: datetime | None = None
        self._reference_exit_reported_key: tuple[str, str] | None = None
        self._reference_exit_position_key: str | None = None
        self._last_reference_missing_alert_at: datetime | None = None
        self._last_virtual_target_alert_at: datetime | None = None
        self._virtual_take_profit_mode: tuple[str, bool] | None = None
        self._hard_exit_retry_at: datetime | None = None

    def seconds_until_next_reference_check(self, now: datetime) -> float:

        if self.reference_exit_check_seconds <= 0 or not self.reference_exits_enabled():
            return math.inf
        if self._last_reference_check_at is None:
            return 0.0
        elapsed = (now - self._last_reference_check_at).total_seconds()
        return max(0.0, self.reference_exit_check_seconds - elapsed)

    def seconds_until_next_reconcile(self, now: datetime) -> float:

        if self.reconcile_position is None:
            return math.inf
        if self._last_reconcile_at is None:
            return 0.0
        elapsed = (now - self._last_reconcile_at).total_seconds()
        return max(0.0, self.reconcile_interval_seconds - elapsed)

    def seconds_until_hard_exit_retry(self, now: datetime) -> float:

        if self._hard_exit_retry_at is None:
            return math.inf
        return max(0.0, (self._hard_exit_retry_at - now).total_seconds())

    async def sync_position_state(self, *, force: bool = False) -> LocalPositionReconciliation | None:

        if self.reconcile_position is None:
            return None
        now = datetime.now(UTC)
        if not force and self.seconds_until_next_reconcile(now) > 0:
            return self._last_reconcile_outcome

        try:
            outcome = await self.reconcile_position()
        except Exception as e:  # noqa: BLE001
            self.logger.warning("Position reconciliation failed: %s", e)
            self._last_reconcile_at = now
            self._last_reconcile_outcome = None
            return None

        self._last_reconcile_at = datetime.now(UTC)
        self._last_reconcile_outcome = outcome
        if outcome.state == RECONCILE_OPEN_EXECUTOR_REPORTED:
            self._last_executor_reported_open_at = outcome.checked_at or now
        return outcome

    def reconciliation(self) -> LocalPositionReconciliation | None:

        return self._last_reconcile_outcome

    def verification(self) -> tuple[str, datetime | None, str | None]:

        outcome = self._last_reconcile_outcome
        return LifecycleProjection.verification(
            reconcile_state=outcome.state if outcome is not None else None,
            checked_at=outcome.checked_at if outcome is not None else None,
            exchange_verified_at=outcome.exchange_verified_at if outcome is not None else None,
            last_reported_at=self._last_executor_reported_open_at,
            detail=outcome.detail if outcome is not None else None,
            now=datetime.now(UTC),
            max_age_seconds=max(
                self.reconcile_interval_seconds * VERIFICATION_FRESHNESS_FACTOR,
                self.reconcile_interval_seconds,
            ),
            paper=self.config.PAPER_MODE,
        )

    def _take_booked_exit_reason(self) -> str | None:

        return self.trading_strategy.take_executor_side_exit_reason() or None

    def _take_local_exit_request(self) -> LocalExitRequest | None:

        return self.trading_strategy.take_local_exit_request()

    async def _publish_local_exit_request(
        self, request: LocalExitRequest | None, *, forwarded: bool | None = None
    ) -> None:

        if request is None:
            return
        if self.trading_strategy.current_position is None:
            self.logger.debug(
                "Local exit %s @ %s already settled before the alert (%s) — nothing to escalate",
                request.reason, request.observed_price, request.state,
            )
            return
        self.logger.critical(
            "LOCAL EXIT CONDITION %s @ %s NOT BOOKED (state=%s, forwarded=%s) — local "
            "position kept, no statistics entry; only executor fill evidence may close "
            "this trade.",
            request.reason,
            request.observed_price,
            request.state,
            "yes" if forwarded else "no",
        )
        if not self.notifier:
            return
        detail = request.detail
        forwarded_text = (
            "The CLOSE was handed to the executor; the position stays until its fill "
            "evidence arrives."
            if forwarded
            else "The CLOSE was NOT handed to the executor (see the log) — check the "
            "executor and the exchange."
        )
        message = (
            "🚨 **Local exit condition — no evidence, no booking** — "
            f"state: {request.state}. {detail} {forwarded_text} "
            "I am not closing the position silently."
        )
        try:
            await self.notifier.send_message(message, channel_id=self.config.MAIN_CHANNEL_ID)
        except Exception as e:  # noqa: BLE001
            self.logger.warning("Failed to send the local-exit alert: %s", e)

    async def _report_local_exit_request(self) -> None:

        await self._publish_local_exit_request(self._take_local_exit_request())

    def _current_position_key(self) -> str:

        position = self.trading_strategy.current_position
        if position is None:
            return str(self.get_symbol() or "?")
        return f"{self.get_symbol()}|{position.entry_time.isoformat()}"

    def _reference_exit_key(self, request: LocalExitRequest) -> tuple[str, str]:

        return (self._current_position_key(), request.reason)

    def _reference_forward_due(self, now: datetime) -> bool:

        if self.forward_local_close is None:
            return False
        if self._last_reference_forward_at is None:
            return True
        elapsed = (now - self._last_reference_forward_at).total_seconds()
        return elapsed >= REFERENCE_FORWARD_RETRY_SECONDS

    def _reference_exit_already_requested(self, now: datetime) -> bool:

        if self._reference_forward_due(now):
            return False
        return self._reference_exit_position_key == self._current_position_key()

    def _warn_missing_reference_price(self, now: datetime) -> None:

        last = self._last_reference_missing_alert_at
        if last is not None and (now - last).total_seconds() < REFERENCE_MISSING_ALERT_SECONDS:
            return
        self._last_reference_missing_alert_at = now
        self.logger.warning(
            "Real-market exit check SKIPPED: no current price for %s — the position is "
            "protected only by the exchange's backstop leg; retrying every %.0fs",
            self.get_symbol(), self.reference_exit_check_seconds,
        )

    def _warn_take_profit_skipped(self, now: datetime, reason: str) -> None:

        last = self._last_virtual_target_alert_at
        if last is not None and (now - last).total_seconds() < REFERENCE_MISSING_ALERT_SECONDS:
            return
        self._last_virtual_target_alert_at = now
        self.logger.warning(
            "Take-profit check SKIPPED for %s: %s — only the stop check and the "
            "exchange backstop protect this position",
            self.get_symbol(), reason,
        )

    def _resolved_virtual_mode(self, outcome: Any) -> bool | None:

        key = self._current_position_key()
        token = getattr(outcome, "snapshot_token", None) if outcome is not None else None
        snapshot = getattr(self.trading_strategy, "position_snapshot_token", None)
        if callable(snapshot) and token is not None and token != snapshot():
            outcome = None
        mode = getattr(outcome, "virtual_take_profit", None) if outcome is not None else None
        if isinstance(mode, bool):
            self._virtual_take_profit_mode = (key, mode)
            return mode
        remembered = self._virtual_take_profit_mode
        return remembered[1] if remembered is not None and remembered[0] == key else None

    async def check_reference_exits(
        self, current_price: float | None, *, virtual_take_profit: bool | None = False
    ) -> None:

        if self.reference_exit_check_seconds <= 0 or not self.reference_exits_enabled():
            return
        if not self.trading_strategy.current_position:
            return

        now = datetime.now(UTC)
        self._last_reference_check_at = now
        if current_price is None:
            self._warn_missing_reference_price(now)
            return

        if self._reference_exit_already_requested(now):
            return

        position_key = self._current_position_key()
        target_price = current_price
        evaluate_target = True
        if virtual_take_profit is True:
            target_price = None
            if self.reference_take_profit_price is not None:
                try:
                    target_price = await self.reference_take_profit_price()
                except Exception as e:  # noqa: BLE001
                    self.logger.warning("Virtual take-profit reference price failed: %s", e)
            evaluate_target = target_price is not None
            if target_price is None:
                self._warn_take_profit_skipped(now, "no fresh production Binance print")
        elif virtual_take_profit is None:
            target_price = None
            evaluate_target = False
            self._warn_take_profit_skipped(
                now, "the executor has not reported the venue protection mode yet"
            )

        try:
            async with self._position_close_lock:
                if self._current_position_key() != position_key:
                    self.logger.debug(
                        "Real-market exit skipped: the position changed while its price was fetched"
                    )
                    return
                await self.trading_strategy.check_reference_exit(
                    current_price,
                    target_price=target_price,
                    evaluate_target=evaluate_target,
                )
        except Exception as e:  # noqa: BLE001
            self.logger.error("Real-market exit check failed: %s", e)
            return

        if self.forward_local_update is not None:
            try:
                await self.forward_local_update()
            except Exception as e:  # noqa: BLE001
                self.logger.error("Forwarding the real-market stop update failed: %s", e)

        request = self._take_local_exit_request()
        if request is None:
            return

        key = self._reference_exit_key(request)
        first_report = key != self._reference_exit_reported_key
        self._reference_exit_reported_key = key
        self._reference_exit_position_key = self._current_position_key()

        forwarded: bool | None = None
        forwarder = self.forward_local_close
        if forwarder is not None and self._reference_forward_due(now):
            self._last_reference_forward_at = now
            try:
                forwarded = bool(await forwarder())
            except Exception as e:  # noqa: BLE001
                self.logger.error("Forwarding the real-market exit failed: %s", e)
                forwarded = False

        if first_report:
            await self._publish_local_exit_request(request, forwarded=forwarded)

    def _streamed_price(self, now: datetime) -> float | None:

        reader = self.latest_market_print
        if reader is None:
            return None
        print_ = reader()
        if print_ is None or not print_.is_fresh(now, self.stream_price_max_age_seconds):
            return None
        return print_.price

    async def _current_market_price(self, now: datetime) -> float | None:

        streamed = self._streamed_price(now)
        if streamed is not None:
            return streamed
        try:
            ticker = await self.fetch_current_ticker()
        except Exception as e:  # noqa: BLE001
            self.logger.warning("Position ticker fetch failed: %s", e)
            return None
        return ExitMonitor.ticker_price(ticker)

    async def _send_position_status(self, position: Any, current_price: float) -> None:

        if not self.notifier:
            return
        verification, verified_at, detail = self.verification()
        try:
            await self.notifier.send_position_status(
                position=position,
                current_price=current_price,
                channel_id=self.config.MAIN_CHANNEL_ID,
                verification=verification,
                verified_at=verified_at,
                verification_detail=detail,
            )
        except TypeError:
            await self.notifier.send_position_status(
                position=position,
                current_price=current_price,
                channel_id=self.config.MAIN_CHANNEL_ID,
            )

    async def check_soft_exit_status(self, current_price: float | None, *, is_candle_close: bool = True) -> None:

        if not self.manages_exits():
            self.logger.debug(
                "Exchange owns the exits (executor enabled): skipping local soft SL/TP evaluation"
            )
            return

        if not (self.trading_strategy.current_position and ExitMonitor.valid_price(current_price)):
            if self.trading_strategy.current_position:
                self.logger.warning(
                    "Soft exit check SKIPPED: open %s position but current price unavailable",
                    self.trading_strategy.current_position.direction,
                )
            return

        if not is_candle_close:
            self.logger.info("Intra-candle check: skipping soft SL/TP evaluation")
            return

        try:
            close_reason = await self.exit_monitor.check_soft_exits(
                self.trading_strategy,
                current_price,
                self._position_close_lock,
            )
            if close_reason:
                await self.handle_position_closed(close_reason)
            else:
                await self._report_local_exit_request()
        except Exception as e:  # noqa: BLE001
            self.logger.error("Error checking position: %s", e)

    async def handle_new_position(self, current_price: float | None) -> None:

        if not self.trading_strategy.current_position:
            return

        try:
            outcome = await self.sync_position_state(force=True)
            if outcome is not None and (outcome.state == RECONCILE_EXIT_BOOKED or outcome.exit_booked):
                reason = self._take_booked_exit_reason() or "exchange-side exit detected"
                self.logger.info("Position already exited on the exchange — skipping the OPEN card")
                await self.handle_position_closed(reason)
                return
            if not self.trading_strategy.current_position:
                self.logger.info("No local position after the pre-status sync — skipping the OPEN card")
                return

            if current_price is None:
                ticker = await self.fetch_current_ticker()
                if ticker:
                    current_price = float(ticker.get("last", ticker.get("close", 0)))
                else:
                    self.logger.warning("No ticker available for initial position status, skipping")
                    return

            await self._send_position_status(self.trading_strategy.current_position, current_price)

            now = datetime.now(UTC)
            await self.save_state(
                last_stop_loss_check_at=now,
                last_take_profit_check_at=now,
                last_status_sent_at=now,
            )
        except Exception as e:  # noqa: BLE001
            self.logger.warning("Error sending initial position status: %s", e)

        await self.start()

    async def handle_position_closed(self, close_reason: str) -> None:

        self.logger.info("Position closed: %s", close_reason)
        if asyncio.current_task() is not self._task:
            await self.stop()
        await self.exit_monitor.clear_state(self.persistence)

        symbol = self.get_symbol()
        if self.notifier and symbol:
            history = await asyncio.to_thread(self.persistence.load_trade_history)
            await self.notifier.send_performance_stats(
                trade_history=history,
                symbol=symbol,
                channel_id=self.config.MAIN_CHANNEL_ID,
            )
        self.persistence.clear_pending_exit_report()
        if self.on_position_closed is not None:
            await self.on_position_closed()

    async def start(self) -> None:

        if self._task and not self._task.done():
            return

        self._task = asyncio.create_task(self._loop(), name="Position-Status-Updates")
        self.active_tasks.add(self._task)
        self._task.add_done_callback(self.active_tasks.discard)
        self.logger.debug("Started position status and exit monitor")

    async def stop(self) -> None:

        if self._task and not self._task.done():
            if asyncio.current_task() is self._task:
                return
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
            self.logger.debug("Stopped position status and exit monitor")

    async def save_state(self, **timestamps: datetime) -> None:

        symbol = self.get_symbol()
        if not symbol:
            self.logger.warning("Skipping position monitor state save because current symbol is unset")
            return
        await self.exit_monitor.save_state(self.persistence, symbol, **timestamps)

    async def run_hard_exit_checks(
        self,
        current_price: float | None,
        now: datetime,
        state: dict[str, Any],
    ) -> str | None:

        if not self.manages_exits():
            due_exits = self.exit_monitor.due_hard_exits(now, state)
            if due_exits:
                self.logger.debug(
                    "Exchange owns the exits (executor enabled): skipping local %s evaluation",
                    ", ".join(due_exits),
                )
                await self.save_state(
                    **{self.exit_monitor.last_check_key(kind): now for kind in due_exits}
                )
            return None

        due_hard_exits = self.exit_monitor.due_hard_exits(now, state)
        close_reason, timestamps = await self.exit_monitor.check_hard_exits(
            self.trading_strategy,
            current_price,
            now,
            state,
            self._position_close_lock,
        )

        if timestamps:
            self._hard_exit_retry_at = None
            await self.save_state(**timestamps)
        elif due_hard_exits and not ExitMonitor.valid_price(current_price):
            if self._hard_exit_retry_at is None:
                self.logger.warning("Skipping hard exit checks because current ticker price is unavailable")
            self._hard_exit_retry_at = now + timedelta(
                seconds=HARD_EXIT_MISSING_PRICE_RETRY_SECONDS
            )
        else:
            self._hard_exit_retry_at = None
        if close_reason is None:
            await self._report_local_exit_request()
        return close_reason

    async def _loop(self) -> None:

        try:
            while self.is_running():
                state = await self.exit_monitor.load_state(self.persistence)
                now = datetime.now(UTC)
                due_delay = self.exit_monitor.seconds_until_next_tick(state, now)
                if self._hard_exit_retry_at is not None:
                    due_delay = max(due_delay, self.seconds_until_hard_exit_retry(now))
                delay_seconds = min(
                    due_delay,
                    self.seconds_until_next_reconcile(now),
                    self.seconds_until_next_reference_check(now),
                )
                if delay_seconds > 0:
                    await self.interruptible_sleep(delay_seconds, respect_force_analysis=False)

                if not self.is_running():
                    break

                if not self.trading_strategy.current_position:
                    self.logger.debug("Position closed, stopping status updates")
                    break

                try:
                    outcome = await self.sync_position_state()
                except Exception as e:  # noqa: BLE001
                    self.logger.warning("Independent position sync failed: %s", e)
                    outcome = None

                if outcome is not None and (outcome.exit_booked or outcome.state == RECONCILE_EXIT_BOOKED):
                    reason = self._take_booked_exit_reason() or "exchange-side exit detected"
                    await self.handle_position_closed(reason)
                    break
                if not self.trading_strategy.current_position:
                    self.logger.debug("Position closed after the exchange sync, stopping status updates")
                    break

                try:
                    state = await self.exit_monitor.load_state(self.persistence)
                    now = datetime.now(UTC)
                    current_price = await self._current_market_price(now)

                    close_reason = await self.run_hard_exit_checks(current_price, now, state)
                    if close_reason:
                        await self.handle_position_closed(close_reason)
                        break

                    await self.check_reference_exits(
                        current_price,
                        virtual_take_profit=self._resolved_virtual_mode(outcome),
                    )
                    if not self.trading_strategy.current_position:
                        self.logger.debug("Position closed after the exit checks, stopping status updates")
                        break

                    if (
                        self.trading_strategy.current_position
                        and self.exit_monitor.is_status_due(now, state)
                    ):
                        if self.notifier and current_price is not None:
                            await self._send_position_status(
                                self.trading_strategy.current_position, current_price
                            )
                            self.logger.debug("Sent position status update")
                        await self.save_state(last_status_sent_at=now)
                except Exception as e:  # noqa: BLE001
                    self.logger.warning("Error running position monitor update: %s", e)
        except asyncio.CancelledError:
            self.logger.debug("Position status loop cancelled")
            raise
