
import asyncio
import io
import math
import os
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from src.analyzer.analysis_context import AnalysisContext
from src.analyzer.cycle_facts import CycleFacts
from src.analyzer.ev_diagnostics import EVCalculator, EVInputs, EVScenarioExtractor
from src.logger.logger import Logger
from src.managers.cycle_metrics import DEFAULT_RELATIVE_PATH, append_cycle, load_cycles
from src.managers.market_data_snapshot import MarketDataSlot, MarketDataSnapshotCache
from src.managers.model_manager import ModelManager
from src.managers.persistence_manager import PersistenceManager
from src.platforms.ai_providers.response_models import ConfluenceFactorsModel
from src.platforms.binance_trade_stream import BinanceTradeStream, MarketPrint
from src.trading import (
    ExitMonitor,
    PositionStatusMonitor,
    TradingBrainService,
    TradingMemoryService,
    TradingStatisticsService,
)
from src.trading.cycle_state import (
    CycleCheckpointStore,
    hash_decision,
    is_duplicate_intent,
)
from src.trading.data_models import ENTRY_SIGNALS, EXIT_SIGNALS, TradeDecision
from src.trading.executor_reconciliation import (
    NON_BOOKED_INTENT_STATES,
    LocalPositionReconciliation,
    position_identity,
)
from src.trading.lifecycle import (
    RECONCILE_UNVERIFIED,
    VERIFICATION_UNVERIFIED,
    CycleState,
    LifecycleProjection,
)
from src.utils.decorators import retry_async_default
from src.utils.time_utils import utc_and_local, utc_stamp
from src.utils.timeframe_validator import TimeframeValidator

if TYPE_CHECKING:
    from src.analyzer.analysis_engine import AnalysisEngine
    from src.config.loader import Config
    from src.dashboard.dashboard_state import DashboardState
    from src.trading.trading_strategy import TradingStrategy


POSITION_UPDATE_INTERVAL = 3600
SLEEP_CHUNK_SIZE = 1.0
CANDLE_BUFFER_SECONDS = 2
ERROR_WAIT_SHORT = 60
ERROR_WAIT_LONG = 300
EXCHANGE_WAIT_INITIAL_SECONDS = 30
EXCHANGE_WAIT_MAX_SECONDS = 300
REFERENCE_TARGET_FUTURE_SKEW_SECONDS = 5.0
PRICE_BROADCAST_INTERVAL_SECONDS = 1.0

ACTIONABLE_RECOMMENDATIONS = frozenset(
    {"BUY", "SELL", "LONG", "SHORT", "UPDATE", "CLOSE", "CLOSE_LONG", "CLOSE_SHORT"}
)


_MARKET_KNOWLEDGE_FALLBACK_MSG = "continuing with cached/partial market knowledge"


@dataclass
class BotServices:
    logger: Logger
    config: "Config"
    shutdown_manager: Any | None
    exchange_manager: Any
    market_analyzer: "AnalysisEngine"
    trading_strategy: "TradingStrategy"
    discord_notifier: Any
    keyboard_handler: Any
    rag_engine: Any
    coingecko_api: Any
    market_api: Any
    alternative_me_api: Any
    http_session: Any
    persistence: PersistenceManager
    model_manager: ModelManager
    brain_service: TradingBrainService
    statistics_service: TradingStatisticsService
    memory_service: TradingMemoryService
    exit_monitor: ExitMonitor
    executor_handler: Any = None
    ev_formatter: Any = None
    dashboard_state: "DashboardState | None" = None
    discord_task: asyncio.Task | None = None
    position_monitor_factory: Callable[[Any], PositionStatusMonitor] | None = None
    force_analysis_event: asyncio.Event | None = None
    market_data_cache: MarketDataSnapshotCache | None = None


class CryptoTradingBot:
    INFERENCE_COST_WINDOW = 20

    @staticmethod
    def _format_utc_and_local(dt: datetime, local_tz=None) -> str:

        return utc_and_local(dt, local_tz)

    def __init__(self, services: BotServices):

        self.logger = services.logger
        self.config = services.config
        self.shutdown_manager = services.shutdown_manager

        self.exchange_manager = services.exchange_manager
        self.market_analyzer = services.market_analyzer
        self.trading_strategy = services.trading_strategy
        self.discord_notifier = services.discord_notifier
        self.keyboard_handler = services.keyboard_handler
        self.rag_engine = services.rag_engine

        self.coingecko_api = services.coingecko_api
        self.market_api = services.market_api
        self.alternative_me_api = services.alternative_me_api
        self.http_session = services.http_session

        self.persistence = services.persistence
        state_dir = self._state_directory()
        self._cycle_checkpoints = CycleCheckpointStore(state_dir / "cycle_state.json")
        self.model_manager = services.model_manager
        self.brain_service = services.brain_service
        self.statistics_service = services.statistics_service
        self.memory_service = services.memory_service
        self.exit_monitor = services.exit_monitor
        self.executor_handler = services.executor_handler
        self.ev_formatter = services.ev_formatter
        self.dashboard_state = services.dashboard_state
        self.market_data_cache = services.market_data_cache

        self._recent_inference_costs: deque[float] = deque(maxlen=self.INFERENCE_COST_WINDOW)
        self._last_inference_cost: float | None = None
        self._seed_inference_costs()

        self.tasks = []
        self.running = False
        self._analyzing_since: datetime | None = None
        self._analysis_response_received = False
        self._cycle_checkpoint_recorded = False
        self._active_tasks = set()
        self._force_analysis = services.force_analysis_event or asyncio.Event()
        self._discord_task = services.discord_task

        self.current_symbol: str | None = None
        self.current_timeframe: str | None = None
        self.current_exchange: Any | None = None
        self.current_exchange_id: str | None = None
        self._market_stream: BinanceTradeStream | None = None
        self._last_price_broadcast_at = 0.0
        self.position_monitor = (
            services.position_monitor_factory(self)
            if services.position_monitor_factory is not None
            else None
        )

    def _state_directory(self) -> Path:

        return Path(self.persistence.data_dir)

    def _pending_entry_hashes(self) -> frozenset[str]:

        return self.trading_strategy.position_intents().pending_entry_hashes()

    def lifecycle_snapshot(self) -> dict[str, Any]:

        now = datetime.now(UTC)
        checkpoint = self._cycle_checkpoints.load()
        position = self.trading_strategy.current_position
        ledger = self.trading_strategy.position_intents()
        if position is not None:
            latest_intent = ledger.latest_for_position(position_identity(position))
        else:
            recent = ledger.recent(1)
            latest_intent = recent[0] if recent else None

        reconciliation = self.position_monitor.reconciliation() if self.position_monitor else None
        if self.position_monitor is not None:
            verification, verified_at, verification_detail = self.position_monitor.verification()
        else:
            verification, verified_at, verification_detail = (
                VERIFICATION_UNVERIFIED,
                None,
                "no exchange verification performed yet",
            )

        phase = LifecycleProjection.position_phase(
            has_position=position is not None,
            intent_action=latest_intent.action if latest_intent is not None else None,
            intent_state=latest_intent.state if latest_intent is not None else None,
            reconcile_state=reconciliation.state if reconciliation is not None else None,
            verification=verification,
        )
        executor_enabled = bool(self.config.EXECUTOR_API_ENABLED)
        executor_state = LifecycleProjection.executor_state(
            executor_enabled,
            reconciliation.state if reconciliation is not None else None,
        )
        brain = (
            self.dashboard_state.get_brain_lifecycle()
            if self.dashboard_state is not None
            else {"status": "idle"}
        )
        if self._analyzing_since is not None:
            cycle_state = CycleState.ANALYZING.value
            cycle_label = LifecycleProjection.cycle_label(cycle_state)
            cycle_severity = LifecycleProjection.cycle_severity(cycle_state)
            cycle_since = self._analyzing_since.isoformat(timespec="seconds")
            cycle_symbol = self.current_symbol
            cycle_detail = None
            cycle_id = None
        else:
            cycle_state = checkpoint.state if checkpoint is not None else None
            cycle_label = LifecycleProjection.cycle_label(
                cycle_state,
                checkpoint.detail if checkpoint is not None else None,
            )
            cycle_severity = LifecycleProjection.cycle_severity(cycle_state)
            cycle_since = checkpoint.ts if checkpoint is not None else None
            cycle_symbol = checkpoint.symbol if checkpoint is not None else self.current_symbol
            cycle_detail = checkpoint.detail if checkpoint is not None else None
            cycle_id = checkpoint.cycle_id if checkpoint is not None else None
        return {
            "generated_at": now.isoformat(timespec="seconds"),
            "cycle": {
                "state": cycle_state,
                "label": cycle_label,
                "severity": cycle_severity,
                "since": cycle_since,
                "age_seconds": LifecycleProjection.age_seconds(cycle_since, now),
                "symbol": cycle_symbol,
                "detail": cycle_detail,
                "cycle_id": cycle_id,
            },
            "position": {
                "has_position": position is not None,
                "symbol": position.symbol if position is not None else self.current_symbol,
                "direction": position.direction if position is not None else None,
                "phase": phase.value,
                "label": LifecycleProjection.position_phase_label(phase),
                "severity": LifecycleProjection.position_phase_severity(phase),
                "verification": {
                    "state": verification,
                    "label": LifecycleProjection.verification_label(verification),
                    "severity": LifecycleProjection.verification_severity(verification),
                    "checked_at": (
                        verified_at.isoformat(timespec="seconds")
                        if verified_at is not None else None
                    ),
                    "age_seconds": LifecycleProjection.age_seconds(verified_at, now),
                    "detail": verification_detail,
                },
                "latest_intent": {
                    "action": latest_intent.action,
                    "state": latest_intent.state,
                    "label": LifecycleProjection.intent_label(latest_intent.state),
                    "at": latest_intent.updated_at or latest_intent.created_at or None,
                    "detail": latest_intent.detail,
                } if latest_intent is not None else None,
            },
            "executor": {
                "enabled": executor_enabled,
                "state": executor_state.value,
                "label": LifecycleProjection.executor_state_label(executor_state),
            },
            "brain": {
                "status": brain.get("status", "idle"),
                "label": LifecycleProjection.brain_label(brain.get("status")),
                "severity": LifecycleProjection.brain_severity(brain.get("status")),
            },
        }

    @staticmethod
    def _finite_non_negative(value: Any) -> float | None:

        if isinstance(value, (bool, str)):
            return None
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        return number if math.isfinite(number) and number >= 0 else None

    def _seed_inference_costs(self) -> None:

        data_dir = self.persistence.data_dir
        try:
            records = load_cycles(
                data_dir / DEFAULT_RELATIVE_PATH,
                limit=self.INFERENCE_COST_WINDOW,
            )
        except (OSError, TypeError, ValueError):
            self.logger.debug("Could not seed inference costs from the cycle journal", exc_info=True)
            return
        for record in records:
            value = self._finite_non_negative(record.get("inference_cost_usd"))
            if value is not None:
                self._recent_inference_costs.append(value)

    def _cost_snapshot(self) -> dict[str, float] | None:

        if self.model_manager is None:
            return None
        raw = self.model_manager.usage_snapshot()
        return {key: self._finite_non_negative(raw.get(key)) or 0.0 for key in ModelManager.USAGE_KEYS}

    def _inference_usage(self, before: dict[str, float] | None) -> dict[str, float] | None:

        if before is None:
            return None
        after = self._cost_snapshot()
        if after is None:
            return None

        cost_delta_raw = after["cost_usd"] - before["cost_usd"]
        prompt_delta_raw = after["input_tokens"] - before["input_tokens"]
        completion_delta_raw = after["output_tokens"] - before["output_tokens"]
        cache_read_delta_raw = after["cache_read_tokens"] - before["cache_read_tokens"]
        cache_write_delta_raw = after["cache_write_tokens"] - before["cache_write_tokens"]
        if (
            cost_delta_raw < 0 or prompt_delta_raw < 0 or completion_delta_raw < 0
            or cache_read_delta_raw < 0 or cache_write_delta_raw < 0
        ):
            self.logger.debug(
                "Inference counters moved backwards (cost %.6f, prompt %.0f, completion %.0f, "
                "cache read %.0f, cache write %.0f); clamping deltas to zero",
                cost_delta_raw, prompt_delta_raw, completion_delta_raw,
                cache_read_delta_raw, cache_write_delta_raw,
            )
        cost_delta = max(0.0, cost_delta_raw)
        prompt_delta = max(0, round(prompt_delta_raw))
        completion_delta = max(0, round(completion_delta_raw))
        cache_read_delta = max(0, round(cache_read_delta_raw))
        cache_write_delta = max(0, round(cache_write_delta_raw))
        before_cache_reports = before.get("cache_reported_calls")
        after_cache_reports = after.get("cache_reported_calls")
        cache_was_reported = (
            True
            if before_cache_reports is None or after_cache_reports is None
            else after_cache_reports > before_cache_reports
        )
        if (
            cost_delta == 0.0 and prompt_delta == 0 and completion_delta == 0
            and cache_read_delta == 0 and cache_write_delta == 0
        ):
            return None

        self._last_inference_cost = cost_delta
        self._recent_inference_costs.append(cost_delta)
        self.logger.info(
            "Cycle inference cost: $%.6f (rolling avg $%.6f)",
            cost_delta, self._average_inference_cost(),
        )
        usage = {
            "inference_cost_usd": cost_delta,
            "prompt_tokens": float(prompt_delta),
            "completion_tokens": float(completion_delta),
        }
        if cache_was_reported:
            usage["cache_read_tokens"] = float(cache_read_delta)
            usage["cache_write_tokens"] = float(cache_write_delta)
        return usage

    def _average_inference_cost(self) -> float:

        if not self._recent_inference_costs:
            return 0.0
        return sum(self._recent_inference_costs) / len(self._recent_inference_costs)

    @property
    def active_tasks(self) -> set[asyncio.Task]:

        return self._active_tasks

    def _require_position_monitor(self) -> PositionStatusMonitor:
        if self.position_monitor is None:
            raise RuntimeError("Position monitor dependency is not configured")
        return self.position_monitor

    async def initialize(self):

        if self.shutdown_manager:
            self.shutdown_manager.register_shutdown_callback(self.shutdown)

            if self.model_manager:
                self.shutdown_manager.register_shutdown_callback(self.model_manager.close)

            if self.executor_handler:
                self.shutdown_manager.register_shutdown_callback(self.executor_handler.close)

    def register_process_shutdown(self) -> None:

        if not self.shutdown_manager:
            return
        if self.keyboard_handler:
            self.shutdown_manager.register_shutdown_callback(self.keyboard_handler.stop_listening)
        if self.rag_engine:
            self.shutdown_manager.register_shutdown_callback(self.rag_engine.close)
        if self.exchange_manager:
            self.shutdown_manager.register_shutdown_callback(self.exchange_manager.shutdown)
        if self.http_session:
            self.shutdown_manager.register_shutdown_callback(self.http_session.close)
        for client in [self.alternative_me_api, self.coingecko_api, self.market_api]:
            if client:
                try:
                    self.shutdown_manager.register_shutdown_callback(client.close)
                except AttributeError:
                    pass

    def start_keyboard(self, *, force_analysis: bool) -> None:

        if force_analysis:
            self.keyboard_handler.register_command("a", self._force_analysis_now, "Force immediate analysis")
        self.keyboard_handler.register_command("h", self._show_help, "Show available keyboard commands")
        self.keyboard_handler.register_command("q", self._request_shutdown, "Quit the application")

        keyboard_task = asyncio.create_task(
            self.keyboard_handler.start_listening(),
            name="Keyboard-Handler"
        )
        self._active_tasks.add(keyboard_task)
        keyboard_task.add_done_callback(self._active_tasks.discard)
        self.tasks.append(keyboard_task)

    async def shutdown(self):

        self.logger.info("Signaling trading loops to stop...")
        self.running = False

        if self._market_stream is not None:
            try:
                await asyncio.wait_for(self._market_stream.stop(), timeout=5.0)
            except TimeoutError:
                self.logger.warning("Market stream stop timed out after 5 s; continuing shutdown")
            self._market_stream = None

        pending_tasks = [task for task in self._active_tasks if task is not asyncio.current_task()]
        if pending_tasks:
            self.logger.info("Cancelling %s bot-specific tasks...", len(pending_tasks))
            for task in pending_tasks:
                if not task.done():
                    task.cancel()
            try:
                await asyncio.wait(pending_tasks, timeout=3.0)
            except TimeoutError:
                self.logger.warning("Bot tasks shutdown timed out")

        if self.discord_notifier:
            try:
                await asyncio.wait_for(self.discord_notifier.shutdown(), timeout=5.0)
            except TimeoutError:
                self.logger.warning("Discord notifier shutdown timed out after 5 s; continuing shutdown")
            except Exception as e:  # noqa: BLE001
                self.logger.warning("Error shutting down Discord notifier: %s", e)

        if self._discord_task and not self._discord_task.done():
            try:
                await asyncio.wait_for(asyncio.shield(self._discord_task), timeout=5.0)
            except TimeoutError:
                self.logger.warning("Discord task did not exit after bot shutdown; cancelling it")
                self._discord_task.cancel()
                try:
                    await self._discord_task
                except asyncio.CancelledError:
                    pass

        self.logger.info("Bot shutdown signaling complete.")


    async def run(self, symbol: str, timeframe: str | None = None):

        self.current_symbol = symbol
        requested_timeframe = timeframe or self.config.TIMEFRAME
        try:
            self.current_timeframe = TimeframeValidator.validate_and_normalize(requested_timeframe)
            self.exit_monitor.timeframe = self.current_timeframe
            self.exit_monitor.validate()
        except ValueError as e:
            self.logger.error("Invalid timeframe or exit monitoring config '%s': %s", requested_timeframe, e)
            return

        self.running = True
        exchange, exchange_id = await self._await_exchange_connectivity(symbol)
        if not exchange:
            return

        self.current_exchange = exchange
        self.current_exchange_id = exchange_id
        self.logger.info("Starting trading for %s on %s", symbol, exchange_id)
        self.logger.info("Timeframe: %s", self.current_timeframe)

        self.market_analyzer.initialize_for_symbol(
            symbol=symbol,
            exchange=exchange,
            timeframe=self.current_timeframe
        )

        await self._start_market_stream()
        check_count = 0

        if self.trading_strategy.current_position:
            position = self.trading_strategy.current_position
            self.logger.info("Existing position: %s @ $%s", position.direction, f"{position.entry_price:,.2f}")
            await self._require_position_monitor().start()
        else:
            self.logger.info("No existing position")

        try:
            await self._fetch_current_ticker()
        except Exception:  # noqa: BLE001
            self.logger.warning("Initial ticker fetch failed, continuing without price")

        last_analysis_time = self._last_cycle_time(self.persistence.get_last_analysis_time())
        if last_analysis_time:
            await self._wait_until_next_timeframe_after(last_analysis_time)
            is_regular_run = True
        else:
            self.logger.info("Crypto Trading Bot ready")
            is_regular_run = not await self._wait_for_next_timeframe(startup=True)

        while self.running:
            try:
                check_count += 1
                await self._execute_trading_check(
                    check_count, force_news_update=is_regular_run, is_candle_close=is_regular_run
                )

                if not self.running:
                    break

                was_forced_wait = await self._wait_for_next_timeframe()
                is_regular_run = not was_forced_wait

            except asyncio.CancelledError:
                self.logger.info("Trading cancelled")
                self.running = False
                break
            except Exception as e:  # noqa: BLE001
                self.logger.error("Error in trading loop: %s", e)
                self._record_cycle_exception(e)
                if self._analysis_response_received:
                    was_forced_wait = await self._wait_for_next_timeframe()
                    is_regular_run = not was_forced_wait
                else:
                    await self._interruptible_sleep(ERROR_WAIT_SHORT)

    async def _await_exchange_connectivity(self, symbol: str) -> tuple[Any, str | None]:

        delay = EXCHANGE_WAIT_INITIAL_SECONDS
        started = time.monotonic()
        attempt = 0
        exchange_id = self.config.MARKET.exchange
        while self.running:
            attempt += 1
            exchange = await self.exchange_manager.find_symbol_on(exchange_id, symbol)
            if exchange:
                if attempt > 1:
                    self.logger.info(
                        "Exchange connectivity restored after %.0fs (%d attempts): %s on %s",
                        time.monotonic() - started, attempt, symbol, exchange_id,
                    )
                return exchange, exchange_id
            reason = self.exchange_manager.unavailable_reason(exchange_id)
            if not reason:
                self.logger.error(
                    "Markets loaded but %s is not listed on %s — check the market row in [general] "
                    "crypto_pairs/pair_exchanges; trading loop not started",
                    symbol, exchange_id,
                )
                self.running = False
                return None, None
            self.logger.warning(
                "Exchange unreachable (attempt %d): %s — staying up and retrying in %.0fs",
                attempt, reason, delay,
            )
            await self._interruptible_sleep(delay, respect_force_analysis=False)
            delay = min(delay * 2, EXCHANGE_WAIT_MAX_SECONDS)
        self.logger.info("Trading loop stopped before the exchange became reachable")
        return None, None

    async def _execute_trading_check(self, check_count: int, force_news_update: bool = True,
                                     is_candle_close: bool = True):

        self._analysis_response_received = False
        self._cycle_checkpoint_recorded = False
        self._analyzing_since = datetime.now(UTC)
        try:
            await self._run_trading_check(check_count, force_news_update, is_candle_close)
        except Exception as error:
            self._record_cycle_exception(error)
            await self._settle_after_cycle_error()
            raise
        finally:
            self._analyzing_since = None

    async def _run_trading_check(self, check_count: int, force_news_update: bool, is_candle_close: bool):

        if self.current_symbol is None:
            self.logger.error("Trading check skipped: no symbol is selected")
            return
        symbol = self.current_symbol
        cost_before = self._cost_snapshot()
        cycle_started = time.perf_counter()
        stage_marks: dict[str, float] = {}
        self._analyzing_since = datetime.now(UTC)
        self._log_check_header(check_count)

        current_ticker, current_price = await self._fetch_ticker_data()
        await self._check_position_status(current_price, is_candle_close=is_candle_close)
        await self._forward_local_exit_request()
        stage_marks["prepare"] = time.perf_counter()
        await self._execute_market_knowledge_update(force_news_update)
        stage_marks["knowledge"] = time.perf_counter()

        reconcile_outcome = await self._reconcile_position_state(source="pre_analysis")
        await self._report_executor_side_exit()
        snapshot_before = self._position_snapshot_token()
        protection_before = self._protection_snapshot()
        protection_version_before = await self._protection_version()

        snapshot = None
        analysis_error: Exception | None = None
        analysis_ticker = current_ticker
        analysis_price = current_price
        if (
            self.market_data_cache is not None
            and self.current_exchange_id is not None
            and self.current_symbol is not None
            and self.current_timeframe is not None
        ):
            slot = MarketDataSlot.for_time(
                self.current_exchange_id, self.current_symbol, self.current_timeframe
            )
            try:
                snapshot = await self.market_data_cache.get(
                    slot,
                    lambda: self.market_analyzer.load_market_data_snapshot(slot, current_ticker),
                )
            except Exception as exc:  # noqa: BLE001
                analysis_error = exc
            else:
                snapshot_price = ExitMonitor.ticker_price(snapshot.current_ticker)
                if snapshot_price is not None:
                    analysis_ticker = snapshot.current_ticker
                    analysis_price = snapshot_price

        self.logger.info("Running market analysis...")
        context_data = await self._build_analysis_context(analysis_price, analysis_ticker)
        ev_inputs = context_data.get("ev_inputs")
        stage_marks["context"] = time.perf_counter()
        result: dict[str, Any]
        if analysis_error is not None:
            result = {"error": str(analysis_error)}
        else:
            if snapshot is not None:
                context_data["market_data_snapshot"] = snapshot
            result = await self.market_analyzer.analyze_market(**context_data)
        stage_marks["analysis"] = time.perf_counter()
        if "error" in result:
            self.logger.error("Analysis failed: %s", result["error"])
            self._cycle_checkpoints.record(
                CycleState.FAILED,
                symbol=self.current_symbol,
                detail="analysis_error",
            )
            self._cycle_checkpoint_recorded = True
            self._analyzing_since = None
            inference_usage = self._inference_usage(cost_before)
            self._record_cycle_metric(
                result=None, decision=None, intent_state=None,
                latency_ms=(time.perf_counter() - cycle_started) * 1000.0,
                error=str(result["error"]),
                inference_usage=inference_usage,
                stages=self._cycle_stages(stage_marks, cycle_started),
            )
            await self.publish_cycle()
            return

        self._analysis_response_received = True
        self._analyzing_since = datetime.now(UTC)
        ev_diagnostics = self._ev_diagnostics(ev_inputs, result.get("ev_scenarios"))
        if ev_diagnostics is not None:
            result["ev_diagnostics"] = ev_diagnostics

        decision_price = await self._fresh_decision_price()
        snapshot_after_analysis = self._position_snapshot_token()
        stale_recommendation = (
            snapshot_before is not None
            and snapshot_after_analysis is not None
            and snapshot_before != snapshot_after_analysis
        )

        demo_capital = float(self.config.DEMO_QUOTE_CAPITAL)
        current_capital = self.statistics_service.get_current_capital(demo_capital)
        result["_portfolio_pnl_pct"] = ((current_capital - demo_capital) / demo_capital * 100) if demo_capital > 0 else 0.0

        await self.persistence.async_save_last_analysis_time()
        previous_pending_hashes = self._pending_entry_hashes()
        if stale_recommendation:
            action = str((result.get("analysis") or {}).get("signal") or "UNKNOWN").upper()
            self.logger.warning(
                "Discarding stale %s recommendation: the position changed during the "
                "analysis (%s -> %s) — not forwarding it to the executor.",
                action, snapshot_before, snapshot_after_analysis,
            )
            decision = None
        else:
            decision = await self.trading_strategy.process_analysis(
                result, symbol, market_price=decision_price
            )

        if self.trading_strategy.current_position and decision is None:
            try:
                await self._require_position_monitor().start()
            except Exception as error:  # noqa: BLE001
                self.logger.warning(
                    "Could not keep the position monitor running after the strategy returned no decision: %s",
                    error,
                )

        protection_after = self._protection_snapshot()
        protection_guard_note = self._protection_guard_note(
            decision, protection_before, protection_after
        )
        if decision is not None and protection_guard_note:
            self.logger.warning(
                "Discarding %s recommendation: %s", decision.action, protection_guard_note
            )
            await self._revert_discarded_update(decision, protection_guard_note)
            decision = None

        protection_version_after = await self._protection_version()
        protection_version_note = self._protection_version_guard(
            decision, protection_version_before, protection_version_after
        )
        if decision is not None and protection_version_note:
            self.logger.warning(
                "Discarding stale %s recommendation: %s", decision.action, protection_version_note
            )
            await self._revert_discarded_update(decision, protection_version_note)
            decision = None

        analysis = result.get("analysis")
        signal = str((analysis or {}).get("signal") or "").upper()
        decision_hash = (
            hash_decision(decision.action, self.current_symbol, analysis)
            if decision is not None and analysis is not None else None
        )
        previous_checkpoint = self._cycle_checkpoints.load()
        checkpoint_duplicate = is_duplicate_intent(previous_checkpoint, decision_hash)
        ledger_duplicate = bool(decision_hash and decision_hash in previous_pending_hashes)
        duplicate_suppressed = False
        if decision is not None and decision.action in ENTRY_SIGNALS and (
            checkpoint_duplicate or ledger_duplicate
        ):
            origin = (
                previous_checkpoint.cycle_id
                if checkpoint_duplicate and previous_checkpoint is not None
                else "intent ledger"
            )
            self.logger.warning(
                "Duplicate intent suppressed: %s already holds %s %s (hash=%s) "
                "without confirmation — reconciling with the executor instead of sending again.",
                origin,
                decision.action, self.current_symbol, decision_hash,
            )
            decision = None
            duplicate_suppressed = True

        paper_close_requested = signal in EXIT_SIGNALS and not self.config.EXECUTOR_API_ENABLED
        paper_exit_reason = (
            self.trading_strategy.take_paper_analysis_exit_reason()
            if not stale_recommendation and not self.config.EXECUTOR_API_ENABLED else None
        )
        missing_paper_quote = paper_close_requested and decision_price is None and not stale_recommendation
        if paper_exit_reason:
            cycle_state = CycleState.DECIDED
            cycle_detail = "paper_close"
        elif decision is not None:
            cycle_state = CycleState.DECIDED
            cycle_detail = "hold" if decision.action == "HOLD" else None
        elif duplicate_suppressed:
            cycle_state = CycleState.INTENT_SENT
            cycle_detail = "duplicate_intent"
        elif stale_recommendation:
            cycle_state = CycleState.SKIPPED
            cycle_detail = "stale_position"
        elif protection_guard_note or protection_version_note:
            cycle_state = CycleState.SKIPPED
            cycle_detail = "protection_changed"
        elif missing_paper_quote:
            cycle_state = CycleState.SKIPPED
            cycle_detail = "paper_quote_unavailable"
        elif signal == "HOLD":
            cycle_state = CycleState.DECIDED
            cycle_detail = "hold"
        else:
            cycle_state = CycleState.SKIPPED
            cycle_detail = "no_decision"

        if paper_exit_reason:
            try:
                await self._require_position_monitor().handle_position_closed(paper_exit_reason)
            except Exception as e:  # noqa: BLE001
                self.logger.warning("Failed to report paper close: %s", e)
        elif decision:
            await self._handle_new_position(decision, current_price)
        else:
            self.logger.info("No trading action taken")
        await self._report_executor_side_exit()
        await self._report_state_divergence()

        intent_state: str | None = "paper_close" if paper_exit_reason else None

        if decision is not None and decision.action == "HOLD" and result.get("analysis"):
            self._patch_rejected_signal_in_response(result, decision)

        if self.executor_handler is not None and analysis and decision is not None:
            forward_delivered = await self.executor_handler.handle(analysis, decision, self.current_symbol)
            if decision.action in ENTRY_SIGNALS:
                await self.trading_strategy.rollback_blocked_entry(
                    symbol, forward_delivered,
                    order_id=decision.order_id,
                )
            if forward_delivered and decision.action in ENTRY_SIGNALS:
                cycle_state = CycleState.INTENT_SENT
                cycle_detail = "forwarded"
            intent_state = await self._resolve_position_intents(decision, forward_delivered)
            if decision.action in ENTRY_SIGNALS or decision.action in ("CLOSE", "UPDATE"):
                if not self.trading_strategy.executor_query_available():
                    cycle_state = CycleState.DECIDED
                    cycle_detail = "executor_disabled"
                elif not forward_delivered:
                    cycle_state = CycleState.FAILED
                    cycle_detail = "forward_failed"
                elif intent_state == "confirmed":
                    cycle_state = CycleState.CONFIRMED
                    cycle_detail = "confirmed"
                elif intent_state in ("unknown", None):
                    cycle_state = CycleState.INTENT_SENT
                    cycle_detail = intent_state or "no_verdict"
                else:
                    cycle_state = CycleState.FAILED
                    cycle_detail = intent_state
        elif decision is not None and decision.action == "HOLD":
            cycle_state = CycleState.DECIDED
            cycle_detail = "hold"
        elif decision is not None and self.executor_handler is None:
            cycle_state = CycleState.DECIDED
            cycle_detail = "executor_disabled"
        elif decision is not None and analysis is None:
            cycle_state = CycleState.DECIDED
            cycle_detail = "no_analysis"

        self._cycle_checkpoints.record(
            cycle_state,
            symbol=self.current_symbol,
            decision_hash=decision_hash,
            detail=cycle_detail,
        )
        self._cycle_checkpoint_recorded = True
        self._analyzing_since = None

        if paper_exit_reason:
            execution_note = "CLOSE simulated locally at the paper fill price with slippage (paper mode)."
        elif missing_paper_quote:
            execution_note = "Paper CLOSE skipped: no fresh valid market price was available."
        else:
            execution_note = self._build_execution_note(
                result, decision, stale_recommendation, reconcile_outcome,
                protection_guard_note=protection_guard_note,
                protection_version_note=protection_version_note,
                intent_state=intent_state,
                duplicate_suppressed=duplicate_suppressed,
            )
        await self._send_discord_notification(result, execution_note=execution_note)
        await self._report_unconfirmed_intent()
        await self._report_rejected_intent()
        await self._save_analysis_data(
            result,
            decision=decision,
            intent_state=intent_state,
            cycle_state=cycle_state,
            cycle_detail=cycle_detail,
        )
        inference_usage = self._inference_usage(cost_before)
        self._record_cycle_metric(
            result=result, decision=decision, intent_state=intent_state,
            latency_ms=(time.perf_counter() - cycle_started) * 1000.0,
            stale=stale_recommendation,
            inference_usage=inference_usage,
            stages=self._cycle_stages(stage_marks, cycle_started),
        )
        await self.publish_cycle()

    def _cycle_stages(self, marks: dict[str, float], started: float) -> dict[str, float]:

        stages: dict[str, float] = {}
        previous = started
        for name in ("prepare", "knowledge", "context", "analysis"):
            mark = marks.get(name)
            if mark is None:
                continue
            stages[name] = round(mark - previous, 1)
            previous = mark
        stages["settle"] = round(time.perf_counter() - previous, 1)
        stages["total"] = round(time.perf_counter() - started, 1)
        self.logger.info(
            "Cycle timings: %s",
            ", ".join(f"{name} {seconds:.1f}s" for name, seconds in stages.items()),
        )
        return stages

    def _record_cycle_metric(
        self,
        *,
        result: dict[str, Any] | None,
        decision: TradeDecision | None,
        intent_state: str | None,
        latency_ms: float,
        stale: bool = False,
        error: str | None = None,
        inference_usage: dict[str, float] | None = None,
        stages: dict[str, float] | None = None,
    ) -> None:

        try:
            result_data = result or {}
            analysis = result_data.get("analysis") or {}
            signal = str(analysis.get("signal") or "UNKNOWN").upper()
            action = decision.action.upper() if decision is not None else "CLOSE" if intent_state == "paper_close" else None
            record: dict[str, Any] = {
                "symbol": self.current_symbol,
                "signal": signal,
                "action": action,
                "intent_state": intent_state,
                "latency_ms": round(latency_ms, 1),
                "stale": bool(stale),
                "guarded": signal in ENTRY_SIGNALS and action is None and not error,
                "error": error,
            }
            if stages:
                record["stages_seconds"] = stages
            provider = result_data.get("provider")
            model = result_data.get("model")
            if isinstance(provider, str) and provider:
                record["provider"] = provider
            if isinstance(model, str) and model:
                record["model"] = model
            if inference_usage is not None:
                record["inference_cost_usd"] = round(
                    float(inference_usage["inference_cost_usd"]), 6
                )
                record["prompt_tokens"] = int(inference_usage["prompt_tokens"])
                record["completion_tokens"] = int(inference_usage["completion_tokens"])
                if "cache_read_tokens" in inference_usage:
                    record["cache_read_tokens"] = int(inference_usage["cache_read_tokens"])
                    record["cache_write_tokens"] = int(inference_usage.get("cache_write_tokens", 0.0))
            confidence = analysis.get("confidence")
            if isinstance(confidence, int) and not isinstance(confidence, bool) and 0 <= confidence <= 100:
                record["confidence"] = confidence
            confluence_factors = self._cycle_confluence_factors(analysis)
            if confluence_factors:
                record["confluence_factors"] = confluence_factors
            news = self._cycle_news_evidence(result_data)
            if news:
                record["news"] = news
            ev_diagnostics = result_data.get("ev_diagnostics")
            if isinstance(ev_diagnostics, dict):
                record["ev_diagnostics"] = ev_diagnostics
            append_cycle(self.persistence.data_dir / DEFAULT_RELATIVE_PATH, record)
        except Exception:
            self.logger.debug("Cycle metrics could not be recorded", exc_info=True)

    @staticmethod
    def _cycle_confluence_factors(analysis: dict[str, Any]) -> dict[str, float]:

        raw = analysis.get("confluence_factors")
        if not isinstance(raw, dict):
            return {}
        factors: dict[str, float] = {}
        for name in ConfluenceFactorsModel.model_fields:
            value = raw.get(name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            if 0.0 <= float(value) <= 100.0:
                factors[name] = round(float(value), 2)
        return factors

    @staticmethod
    def _cycle_news_evidence(result_data: dict[str, Any]) -> dict[str, Any] | None:

        articles = result_data.get("article_urls") or {}
        query = result_data.get("rag_query")
        if not articles and not query:
            return None
        return {
            "query": query,
            "articles": [
                {"title": title, "url": url} for title, url in sorted(articles.items())
            ],
        }

    async def forward_local_exit_request(self) -> str | None:

        return await self._forward_local_exit_request()

    async def forward_local_update_request(self) -> str | None:

        if self.executor_handler is None or not self.config.EXECUTOR_API_ENABLED:
            return None
        decision = self.trading_strategy.take_pending_local_update_decision()
        if decision is None:
            return None
        try:
            delivered = await self.executor_handler.handle(
                {"signal": "UPDATE"}, decision, self.current_symbol
            )
        except Exception as e:  # noqa: BLE001
            self.logger.error("Forwarding the profit-lock update failed: %s", e)
            delivered = False
        self.logger.warning(
            "Profit-lock UPDATE forwarded for %s (order_id=%s, delivered=%s) — local stop is "
            "already tightened; executor confirmation remains pending until evidence arrives.",
            self.current_symbol, decision.order_id, delivered,
        )
        return await self._resolve_position_intents(decision, delivered)

    async def _forward_local_exit_request(self) -> str | None:

        if self.executor_handler is None:
            return None
        decision = self.trading_strategy.take_pending_local_close_decision()
        if decision is None:
            return None

        try:
            delivered = await self.executor_handler.handle(
                {"signal": "CLOSE"}, decision, self.current_symbol
            )
        except Exception as e:  # noqa: BLE001
            self.logger.error("Forwarding the local exit recommendation failed: %s", e)
            delivered = False
        self.logger.warning(
            "Local exit recommendation forwarded for %s (order_id=%s, delivered=%s) — the "
            "local position is NOT closed until the executor's fill evidence arrives.",
            self.current_symbol, decision.order_id, delivered,
        )
        intent_state = await self._resolve_position_intents(decision, delivered)
        await self._report_executor_side_exit()
        return intent_state

    async def _reconcile_position_state(self, source: str) -> LocalPositionReconciliation | None:

        try:
            return await self.trading_strategy.reconcile_local_position(source=source)
        except Exception as e:  # noqa: BLE001
            self.logger.warning("Position reconciliation (%s) failed: %s", source, e)
            return None

    async def _resolve_position_intents(self, decision: TradeDecision, delivered: bool) -> str | None:

        try:
            return await self.trading_strategy.resolve_position_intents_after_forward(
                order_id=decision.order_id,
                delivered=delivered,
            )
        except Exception as e:  # noqa: BLE001
            self.logger.warning("Failed to resolve the forwarded position intent: %s", e)
            return None

    async def _report_unconfirmed_intent(self) -> None:

        alert = self.trading_strategy.take_unconfirmed_intent_alert()
        if not alert:
            return
        captured = self.trading_strategy.unconfirmed_intent_alert_captured_at()
        self.logger.critical(
            "UNCONFIRMED POSITION INTENT (captured %s): %s",
            captured.strftime("%Y-%m-%d %H:%M:%S UTC") if isinstance(captured, datetime) else "unknown",
            alert,
        )
        if self.discord_notifier is None:
            return
        try:
            await self.discord_notifier.send_message(
                "⚠️ **Unconfirmed command** — it was sent to the executor, but there is no "
                f"proof it was executed: {alert}. I am not changing the local state and not "
                "closing the position silently — check the exchange.",
                channel_id=self.config.MAIN_CHANNEL_ID,
            )
        except Exception as e:  # noqa: BLE001
            self.logger.warning("Failed to send the unconfirmed-intent alert: %s", e)

    async def _report_rejected_intent(self) -> None:

        alert = self.trading_strategy.take_rejected_intent_alert()
        if not alert:
            return
        self.logger.warning("REFUSED POSITION INTENT: %s", alert)
        if self.discord_notifier is None:
            return
        try:
            await self.discord_notifier.send_message(
                "🚫 **Command refused by the bot** — it never reached the executor and "
                f"nothing changed on the exchange: {alert} The next analysis sees this "
                "refusal, so the model will not keep assuming the order went through.",
                channel_id=self.config.MAIN_CHANNEL_ID,
            )
        except Exception as e:  # noqa: BLE001
            self.logger.warning("Failed to send the rejected-intent alert: %s", e)

    def _position_snapshot_token(self) -> str:

        return self.trading_strategy.position_snapshot_token()

    def _protection_snapshot(self) -> tuple[float | None, float | None] | None:

        return self.trading_strategy.protection_snapshot()

    async def _revert_discarded_update(self, decision: TradeDecision, reason: str) -> None:

        await self.trading_strategy.revert_unforwarded_update(
            order_id=decision.order_id,
            reason=reason,
        )

    async def _protection_version(self) -> str | None:

        try:
            return await self.trading_strategy.executor_protection_version()
        except Exception as e:  # noqa: BLE001
            self.logger.warning("Protection version query failed: %s", e)
            return None

    def _protection_version_guard(
        self,
        decision: TradeDecision | None,
        version_before: str | None,
        version_after: str | None,
    ) -> str | None:

        if decision is None or decision.action != "UPDATE":
            return None
        if not version_before or not version_after:
            return None
        if version_before == version_after:
            return None
        return (
            f"the protection version changed during the analysis ({version_before} -> "
            f"{version_after}) — the UPDATE describes outdated protection"
        )

    def _protection_guard_note(
        self,
        decision: TradeDecision | None,
        protection_before: tuple[Any, Any] | None,
        protection_after: tuple[Any, Any] | None,
    ) -> str | None:

        if decision is None or decision.action != "UPDATE":
            return None
        if protection_before is None or protection_after is None:
            return None
        if protection_before == protection_after:
            return None
        return self.trading_strategy.protection_loosening_reason(decision)

    def _build_execution_note(
        self,
        result: dict[str, Any],
        decision: TradeDecision | None,
        stale_recommendation: bool,
        reconcile_outcome: LocalPositionReconciliation | None,
        protection_guard_note: str | None = None,
        protection_version_note: str | None = None,
        intent_state: str | None = None,
        duplicate_suppressed: bool = False,
    ) -> str | None:

        analysis = result.get("analysis") or {}
        signal = str(analysis.get("signal") or "").upper()
        if signal not in ACTIONABLE_RECOMMENDATIONS:
            return None

        action = decision.action.upper() if decision is not None else ""
        if decision is not None and action in ACTIONABLE_RECOMMENDATIONS:
            if intent_state in NON_BOOKED_INTENT_STATES:
                return (
                    f"Recommendation {signal} was SENT to the executor, but its execution "
                    f"is UNCONFIRMED (state: {intent_state}) — no proof from the executor. "
                    f"The local state and statistics do NOT count it as executed; the local "
                    f"position stays unchanged."
                )
            return None

        if duplicate_suppressed:
            reason = (
                "the same entry is already pending at the executor without a confirmation — "
                "it is being reconciled instead of being sent again"
            )
        elif protection_version_note:
            reason = (
                "the position protection was replaced during the analysis, so the proposed "
                f"UPDATE describes an outdated state: {protection_version_note}"
            )
        elif protection_guard_note:
            reason = (
                "the position protection changed during the analysis and the proposed UPDATE "
                f"would loosen the protection: {protection_guard_note}"
            )
        elif stale_recommendation:
            reason = (
                "the position changed during the analysis (an exit or an exchange close "
                "was detected) — the result describes an outdated position, so it was not "
                "executed and not turned into a new entry"
            )
        elif decision is not None and action == "HOLD":
            detail = decision.reasoning or "no reason given"
            reason = f"the strategy rejected the recommendation: {detail}"
        elif reconcile_outcome is not None and reconcile_outcome.state == RECONCILE_UNVERIFIED:
            detail = reconcile_outcome.detail or "no reply from the executor"
            reason = f"the exchange did not confirm the position state ({detail}) — not executed"
        elif self.trading_strategy.current_position is None:
            reason = (
                "no open local position (exit detected/settled) — "
                "there is nothing to update or close"
            )
        else:
            reason = (
                "the strategy did not execute the recommendation (update interval, guard or "
                "missing confirmation) — the local position is still open"
            )
        return f"Recommendation {signal} NOT executed: {reason}."

    def _log_check_header(self, check_count: int):

        current_time = datetime.now(UTC)
        self.logger.info("=" * 60)
        self.logger.info("Trading Check #%s at %s", check_count, self._format_utc_and_local(current_time))
        self.logger.info("=" * 60)

    async def _fetch_ticker_data(self):

        try:
            current_ticker = await self._fetch_current_ticker()
            if current_ticker:
                return current_ticker, ExitMonitor.ticker_price(current_ticker)
        except Exception as e:  # noqa: BLE001
            self.logger.warning("Could not fetch current ticker: %s", e)
        return None, None

    async def _fresh_decision_price(self) -> float | None:

        _, fresh_price = await self._fetch_ticker_data()
        if fresh_price is None or not math.isfinite(fresh_price) or fresh_price <= 0:
            self.logger.warning(
                "No fresh ticker price before the decision — the breakeven floor stays off this cycle"
            )
            return None
        return fresh_price

    async def _check_position_status(self, current_price: float | None, *, is_candle_close: bool = True):

        await self._require_position_monitor().check_soft_exit_status(current_price, is_candle_close=is_candle_close)

    async def _execute_market_knowledge_update(self, force_news_update: bool):

        timeout_seconds = max(1, int(self.config.RAG_UPDATE_TIMEOUT))
        analysis_type = "Regular Analysis" if force_news_update else "Forced Analysis"
        self.logger.info(
            "Updating market knowledge (%s, timeout=%ss)...",
            analysis_type,
            timeout_seconds,
        )

        update_start = time.perf_counter()
        updated = False
        try:
            updated = await asyncio.wait_for(
                self.rag_engine.update_if_needed(force_update=force_news_update),
                timeout=timeout_seconds,
            )
            self.logger.debug(
                "Market knowledge update completed in %.1fs (updated=%s)",
                time.perf_counter() - update_start,
                updated,
            )
        except TimeoutError:
            self.logger.warning(
                "Market knowledge update timed out after %.1fs (limit=%ss); %s",
                time.perf_counter() - update_start,
                timeout_seconds,
                _MARKET_KNOWLEDGE_FALLBACK_MSG,
            )
        except Exception as e:  # noqa: BLE001
            self.logger.error(
                "Market knowledge update failed after %.1fs: %s; %s",
                time.perf_counter() - update_start,
                e,
                _MARKET_KNOWLEDGE_FALLBACK_MSG,
            )
        if updated:
            await self._publish_news()

    async def _start_market_stream(self) -> None:

        if self.current_exchange_id != BinanceTradeStream.EXCHANGE_ID or self.config.EXCHANGE_SANDBOX:
            self.logger.info(
                "Shared Binance trade stream is off: exchange=%s sandbox=%s",
                self.current_exchange_id,
                self.config.EXCHANGE_SANDBOX,
            )
            return
        if not self.current_symbol:
            return
        stream = BinanceTradeStream(
            self.logger,
            self.current_symbol,
            on_print=self._on_market_print,
        )
        self._market_stream = stream
        await stream.start()

    async def _on_market_print(self, print_: MarketPrint) -> None:

        position = self.trading_strategy.current_position
        if position is not None:
            await self.trading_strategy.record_market_print(print_.price)
        traded_at = datetime.fromtimestamp(print_.timestamp_ms / 1000.0, tz=UTC)
        state = self.dashboard_state
        if state is None:
            return
        await state.update_price(print_.price, traded_at)
        if position is None:
            return
        now = time.monotonic()
        if now - self._last_price_broadcast_at < PRICE_BROADCAST_INTERVAL_SECONDS:
            return
        self._last_price_broadcast_at = now
        await state.broadcast_price(print_.price, traded_at.isoformat())

    def latest_market_print(self) -> MarketPrint | None:

        stream = self._market_stream
        if stream is None:
            return None
        return stream.latest()

    async def publish_cycle(self) -> None:

        state = self.dashboard_state
        if state is None:
            return
        await state.publish_cycle()

    async def publish_trade_closed(self) -> None:

        state = self.dashboard_state
        if state is None:
            return
        await state.publish_trade_closed()

    async def _publish_news(self) -> None:

        state = self.dashboard_state
        if state is None:
            return
        await state.publish_news()

    async def _build_analysis_context(self, current_price: float | None, current_ticker) -> dict[str, Any]:

        position_context = self.trading_strategy.get_position_context(current_price)
        statistics_context = self.statistics_service.get_context()

        if statistics_context:
            position_context = f"{position_context}\n\n{statistics_context}"

        previous_data = await self.persistence.async_load_previous_response()
        previous_data = PersistenceManager.scope_previous_response(
            previous_data, self.current_symbol, self.current_timeframe
        )
        previous_response = previous_data.get("response") if previous_data else None
        previous_indicators = previous_data.get("technical_indicators") if previous_data else None
        earlier_responses = (previous_data or {}).get("earlier_responses") or []
        previous_cycle_facts = (previous_data or {}).get("cycle_facts")

        last_analysis_time_str = self._get_formatted_last_analysis_time()
        dynamic_thresholds = self.brain_service.get_dynamic_thresholds()

        ev_inputs = self._ev_inputs()
        return {
            "previous_response": previous_response,
            "earlier_responses": earlier_responses,
            "previous_indicators": previous_indicators,
            "previous_cycle_facts": previous_cycle_facts,
            "position_context": position_context,
            "brain_service": self.brain_service,
            "last_analysis_time": last_analysis_time_str,
            "current_ticker": current_ticker,
            "dynamic_thresholds": dynamic_thresholds,
            "ev_inputs": ev_inputs,
        }

    def _get_formatted_last_analysis_time(self) -> str | None:

        last_analysis_time_obj = self.persistence.get_last_analysis_time()
        if not last_analysis_time_obj:
            return None

        return utc_stamp(last_analysis_time_obj)

    def _ev_inputs(self) -> EVInputs | None:

        if self.ev_formatter is None:
            return None
        demo_capital = float(self.config.DEMO_QUOTE_CAPITAL)
        current_capital = self.statistics_service.get_current_capital(demo_capital)
        return self.ev_formatter.ev_inputs(current_capital, self._average_inference_cost())

    def _ev_diagnostics(
        self, inputs: EVInputs | None, raw_scenarios: Any
    ) -> dict[str, Any] | None:

        if inputs is None or not isinstance(raw_scenarios, list) or not raw_scenarios:
            return None
        calculator = EVCalculator()
        scenarios = EVScenarioExtractor().extract({"ev_scenarios": raw_scenarios})
        results = [calculator.evaluate(inputs, scenario).to_record() for scenario in scenarios]
        if not results:
            return None
        return {
            "basis": "model scenario before execution normalization",
            "capital": round(inputs.capital, 2),
            "fee_percent": inputs.fee_percent,
            "inference_cost_usd": round(inputs.inference_cost_usd, 6),
            "scenarios": results,
        }

    async def _report_executor_side_exit(self) -> None:

        reason = self.trading_strategy.take_executor_side_exit_reason()
        if not reason:
            return

        self.logger.info("Exchange-side exit booked (%s) — sending performance summary", reason)
        try:
            await self._require_position_monitor().handle_position_closed(reason)
        except Exception as e:  # noqa: BLE001
            self.logger.warning("Failed to report exchange-side exit: %s", e)

    async def _handle_new_position(self, decision: TradeDecision, current_price: float | None):

        if decision.action not in ENTRY_SIGNALS:
            self.logger.debug(
                "_handle_new_position skipped for non-entry action: %s", decision.action
            )
            return
        if not self.trading_strategy.current_position:
            self.logger.warning(
                "Expected current_position after %s action but position is None — "
                "skipping position monitor start",
                decision.action,
            )
            return

        await self._require_position_monitor().handle_new_position(current_price)

    async def _send_discord_notification(self, result: dict[str, Any], execution_note: str | None = None):

        if self.discord_notifier:
            analysis = result.get("analysis") or {}
            signal = str(analysis.get("signal") or "").upper()
            if signal not in ACTIONABLE_RECOMMENDATIONS:
                return
            chart_image = None
            last_chart_buffer = self.market_analyzer.last_chart_buffer
            if last_chart_buffer is not None:
                last_chart_buffer.seek(0)
                chart_image = io.BytesIO(last_chart_buffer.getvalue())
                chart_image.seek(0)

            await self.discord_notifier.send_analysis_notification(
                result=result,
                symbol=self.current_symbol,
                timeframe=self.current_timeframe,
                channel_id=self.config.MAIN_CHANNEL_ID,
                chart_image=chart_image,
                execution_note=execution_note
            )

    async def _save_analysis_data(
        self,
        result: dict[str, Any],
        decision: TradeDecision | None = None,
        intent_state: str | None = None,
        cycle_state: CycleState | None = None,
        cycle_detail: str | None = None,
    ):

        raw_response = result.get("raw_response", "")
        if raw_response:
            technical_data = result.get("technical_data")
            generated_prompt = result.get("generated_prompt")
            try:
                cycle_facts = self._build_cycle_facts(
                    result, decision, intent_state, cycle_state, cycle_detail
                )
            except Exception:
                self.logger.debug("Cycle facts could not be built", exc_info=True)
                cycle_facts = None
            await self.persistence.async_save_previous_response(
                raw_response,
                technical_data,
                generated_prompt,
                self.current_symbol,
                self.current_timeframe,
                cycle_facts,
            )
        generated_system_prompt = result.get("generated_system_prompt")
        if generated_system_prompt:
            await asyncio.to_thread(self.persistence.save_system_prompt, generated_system_prompt)

    def _build_cycle_facts(
        self,
        result: dict[str, Any],
        decision: TradeDecision | None,
        intent_state: str | None,
        cycle_state: CycleState | None,
        cycle_detail: str | None,
    ) -> dict[str, Any]:

        context: AnalysisContext | None = self.market_analyzer.context
        return CycleFacts.build(
            context, result, decision, intent_state, cycle_state, cycle_detail
        )

    def _patch_rejected_signal_in_response(
        self, result: dict[str, Any], decision: TradeDecision
    ) -> None:

        import re

        raw = result.get("raw_response", "")
        if not raw:
            return
        analysis = result.get("analysis") or {}
        signal = str(analysis.get("signal") or "")
        if signal.upper() not in ENTRY_SIGNALS:
            return
        reason = decision.reasoning or "Blocked by trading strategy guard"
        raw = re.sub(
            rf'"signal"\s*:\s*"{re.escape(signal)}"',
            '"signal": "HOLD"',
            raw,
            count=1,
            flags=re.IGNORECASE,
        )
        match = re.search(r"```json\s*\{.*?\}\s*```", raw, re.DOTALL)
        if match:
            pos = match.end()
            raw = raw[:pos] + "\n\n⚠️  REJECTED: " + reason + raw[pos:]
        result["raw_response"] = raw

    @retry_async_default
    async def _fetch_current_ticker(self) -> dict[str, Any] | None:

        if self.current_exchange is None or self.current_symbol is None:
            return None
        ticker = await self.current_exchange.fetch_ticker(self.current_symbol)
        if ticker and self.dashboard_state:
            price = ExitMonitor.ticker_price(ticker)
            if price is not None:
                await self.dashboard_state.update_price(price)
        return ticker

    async def fetch_current_ticker(self) -> dict[str, Any] | None:

        return await self._fetch_current_ticker()

    async def reference_take_profit_price(self) -> float | None:

        if self.current_exchange is None or self.current_symbol is None:
            return None
        if self.current_exchange_id != BinanceTradeStream.EXCHANGE_ID or self.config.EXCHANGE_SANDBOX:
            return None
        if self.current_symbol != self.config.CRYPTO_PAIR:
            return None
        max_age = float(self.config.REFERENCE_PRICE_MAX_AGE_SECONDS)
        streamed = self.latest_market_print()
        if streamed is not None and streamed.is_fresh(
            datetime.now(UTC), max_age
        ):
            return streamed.price
        try:
            trades = await self.current_exchange.fetch_trades(self.current_symbol, limit=1)
        except Exception as e:  # noqa: BLE001
            self.logger.debug("Production Binance reference trade unavailable: %s", e)
            return None
        if not trades:
            return None
        trade = trades[-1]
        if not isinstance(trade, dict) or trade.get("symbol") != self.current_symbol:
            return None
        raw_price = trade.get("price")
        raw_stamp = trade.get("timestamp")
        if isinstance(raw_price, bool) or isinstance(raw_stamp, bool):
            return None
        if not isinstance(raw_price, (int, float)) or not isinstance(raw_stamp, (int, float)):
            return None
        price = float(raw_price)
        stamp = float(raw_stamp)
        if not math.isfinite(price) or price <= 0 or not math.isfinite(stamp):
            return None
        age = datetime.now(UTC).timestamp() - stamp / 1000.0
        if age > max_age or age < -REFERENCE_TARGET_FUTURE_SKEW_SECONDS:
            return None
        return price

    def _calculate_next_check(self, source_time_ms: int) -> tuple[float, datetime]:

        if self.current_timeframe is None:
            raise ValueError("current timeframe is not set")
        timeframe = self.current_timeframe
        current_time_ms = int(time.time() * 1000)
        next_candle_ms = TimeframeValidator.calculate_next_candle_time(source_time_ms, timeframe)
        delay_ms = next_candle_ms - current_time_ms + (CANDLE_BUFFER_SECONDS * 1000)
        delay_seconds = max(0, delay_ms / 1000)
        next_check_time = datetime.fromtimestamp(next_candle_ms / 1000, UTC)
        return delay_seconds, next_check_time

    def _last_cycle_time(self, persisted: datetime | None) -> datetime | None:

        store = getattr(self, "_cycle_checkpoints", None)
        if store is None:
            return persisted
        checkpoint = store.load()
        if checkpoint is None:
            return persisted
        checkpoint_time = LifecycleProjection.parse_timestamp(checkpoint.ts)
        if persisted is None:
            return checkpoint_time
        if checkpoint_time is None:
            return persisted
        return max(persisted, checkpoint_time)

    async def _settle_after_cycle_error(self) -> None:

        if not self._analysis_response_received:
            return
        take_reason = getattr(self.trading_strategy, "take_paper_analysis_exit_reason", None)
        paper_exit_reason = take_reason() if callable(take_reason) else None
        if isinstance(paper_exit_reason, str) and paper_exit_reason:
            try:
                await self._require_position_monitor().handle_position_closed(paper_exit_reason)
            except Exception as error:  # noqa: BLE001
                self.logger.warning("Failed to report paper close after a cycle error: %s", error)
        if self.trading_strategy.current_position:
            try:
                await self._require_position_monitor().start()
            except Exception as error:  # noqa: BLE001
                self.logger.warning("Failed to keep the position monitor running after a cycle error: %s", error)

    def _record_cycle_exception(self, error: Exception) -> None:

        if self._cycle_checkpoint_recorded or not self._analysis_response_received:
            return
        try:
            self._cycle_checkpoints.record(
                CycleState.FAILED,
                symbol=self.current_symbol,
                detail="analysis_error",
            )
            self._cycle_checkpoint_recorded = True
            self.logger.debug("Recorded failed checkpoint after post-response error", exc_info=error)
        except Exception as checkpoint_error:  # noqa: BLE001
            self.logger.error("Could not record failed checkpoint: %s", checkpoint_error)

    async def _wait_for_next_timeframe(self, *, startup: bool = False):

        try:
            current_time_ms = int(time.time() * 1000)
            if startup:
                current_time_ms -= CANDLE_BUFFER_SECONDS * 1000
            delay_seconds, next_check_time = self._calculate_next_check(current_time_ms)

            self.logger.info(
                "Next check at %s (in %.0fs)",
                self._format_utc_and_local(next_check_time),
                delay_seconds
            )
            if self.dashboard_state:
                await self.dashboard_state.update_next_check(next_check_time)
            return await self._interruptible_sleep(delay_seconds)

        except Exception as e:  # noqa: BLE001
            self.logger.error("Error calculating next timeframe: %s", e)
            await self._interruptible_sleep(ERROR_WAIT_LONG)
            return False

    async def _wait_until_next_timeframe_after(self, last_time: datetime):

        try:
            if last_time.tzinfo is None:
                last_time = last_time.replace(tzinfo=UTC)

            current_time_ms = int(time.time() * 1000)
            last_time_ms = int(last_time.timestamp() * 1000)

            delay_seconds, next_check_time = self._calculate_next_check(last_time_ms)

            next_candle_ms = int(next_check_time.timestamp() * 1000) - (CANDLE_BUFFER_SECONDS * 1000)
            if current_time_ms >= next_candle_ms:
                self.logger.info(
                    "Resuming from last analysis at %s. Next candle already passed - proceeding immediately",
                    self._format_utc_and_local(last_time)
                )
                self.logger.info("Crypto Trading Bot ready")
                return

            is_same = TimeframeValidator.is_same_candle(current_time_ms, last_time_ms, self.current_timeframe)  # type: ignore

            context_msg = "Still in same candle" if is_same else "Waiting for next candle"
            self.logger.info(
                "Resuming from last analysis at %s. %s - next check at %s (in %.0fs)",
                self._format_utc_and_local(last_time),
                context_msg,
                self._format_utc_and_local(next_check_time),
                delay_seconds
            )
            self.logger.info("Crypto Trading Bot ready")

            if self.dashboard_state:
                await self.dashboard_state.update_next_check(next_check_time)
            await self._interruptible_sleep(delay_seconds)

        except Exception as e:  # noqa: BLE001
            self.logger.error("Error calculating wait time: %s", e)
            await self._interruptible_sleep(ERROR_WAIT_SHORT)

    async def interruptible_sleep(self, seconds: float, respect_force_analysis: bool = True) -> bool:

        return await self._interruptible_sleep(seconds, respect_force_analysis=respect_force_analysis)

    async def _interruptible_sleep(self, seconds: float, respect_force_analysis: bool = True):

        start_time = time.monotonic()

        try:
            while self.running:
                elapsed = time.monotonic() - start_time
                if elapsed >= seconds:
                    break

                if respect_force_analysis and self._force_analysis.is_set():
                    self._force_analysis.clear()
                    self.logger.info("Force analysis triggered - interrupting wait")
                    return True

                remaining = seconds - elapsed
                sleep_time = min(SLEEP_CHUNK_SIZE, remaining)
                await asyncio.sleep(sleep_time)
        except asyncio.CancelledError:
            self.logger.debug("Interruptible sleep cancelled during shutdown")
            return False

        return False

    async def _force_analysis_now(self):

        self.logger.info("Forcing immediate analysis...")
        self._force_analysis.set()

    async def _show_help(self):

        self.keyboard_handler.display_help()

    async def _request_shutdown(self):

        self.logger.info("Shutdown requested via keyboard command")
        if self.shutdown_manager:
            if not self.shutdown_manager.request_shutdown():
                self.logger.info("Shutdown already in progress")
        else:
            self.running = False
            for task in self.tasks:
                if not task.done():
                    task.cancel()

    def request_reload(self) -> str | None:

        if not self.shutdown_manager:
            return "Restart is unavailable: shutdown manager missing."
        if os.environ.get("LLM_TRADER_RELOAD_SUPPORTED") != "1":
            self.logger.warning(
                "Reload requested, but this launch cannot restart in place "
                "(start the bot via scripts/start_script_main.ps1). Use 'q' to quit."
            )
            return (
                "This launch cannot restart in place. Start the bot via "
                "scripts/start_script_main.ps1 and use this button again."
            )
        if not self.shutdown_manager.request_reload():
            return "A shutdown is already in progress."
        self.logger.info("Reload requested - shutting down for in-place restart...")
        self.running = False
        return None

    async def _report_state_divergence(self) -> None:

        message = self.trading_strategy.take_state_divergence()
        if not message:
            return
        self.logger.critical("State divergence reported to the operator: %s", message)
        if self.discord_notifier is None:
            return
        try:
            await self.discord_notifier.send_message(
                "⚠️ **Bot/exchange state divergence** — I did not book the close, "
                f"because the executor has no exit record. {message}. Check the exchange "
                "for SL/TP orders and the balance, then let me know — I will fix the state.",
                channel_id=self.config.MAIN_CHANNEL_ID,
            )
        except Exception as e:  # noqa: BLE001
            self.logger.warning("Failed to send state-divergence alert: %s", e)
