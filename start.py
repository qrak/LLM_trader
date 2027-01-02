

import asyncio
import atexit
import faulthandler
import hashlib
import logging
import os
import sys
import threading
import time
import warnings
from datetime import UTC, datetime
from pathlib import Path
from typing import TextIO

from rich.console import Console
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)

from src.app import BotServices, CryptoTradingBot
from src.composition.provisioners import ProvisioningMixin
from src.composition.startup_support import (
    build_startup_banner,
    show_error_dialog,
)
from src.config.loader import Config, config
from src.logger.logger import Logger
from src.logger.market_log_context import MarketLogContext
from src.managers.market_data_snapshot import MarketDataSnapshotCache
from src.platforms.ai_providers import CommandCodeRequestPacer
from src.platforms.provider_session_store import ProviderSessionStore
from src.trading import (
    ExecutorHandler,
    PositionStatusMonitor,
)
from src.utils.graceful_shutdown_manager import GracefulShutdownManager
from src.utils.market_registry import MarketRegistry
from src.utils.token_counter import CostStorage

# pylint: disable=wrong-import-position

warnings.filterwarnings("ignore", category=SyntaxWarning, module="docopt")
warnings.filterwarnings("ignore", category=DeprecationWarning, module="discord")
warnings.filterwarnings("ignore", category=DeprecationWarning, module="google.genai")


class SingleInstanceLock:
    def __init__(
        self, app_name: str = ".llm_trader.lock", logger: Logger | None = None
    ):
        self.lock_file_path = Path.home() / app_name
        self._lock_handle: int | None = None
        self._mutex_handle = None
        self.logger = logger or logging.getLogger(__name__)

    def _acquire_windows_mutex(self) -> bool:

        try:
            import ctypes

            lock_key = hashlib.sha1(
                str(self.lock_file_path).encode("utf-8")
            ).hexdigest()[:16]
            mutex_name = f"Local\\LLMTraderSingleInstance_{lock_key}"
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            handle = kernel32.CreateMutexW(None, False, mutex_name)
            if not handle:
                return True

            self._mutex_handle = handle
            ERROR_ALREADY_EXISTS = 183
            if ctypes.get_last_error() == ERROR_ALREADY_EXISTS:
                kernel32.CloseHandle(handle)
                self._mutex_handle = None
                return False
            return True
        except Exception:  # noqa: BLE001
            return True

    def _release_windows_mutex(self) -> None:
        if self._mutex_handle:
            try:
                import ctypes

                kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
                kernel32.CloseHandle(self._mutex_handle)
            except Exception:
                self.logger.exception("Failed to release Windows mutex handle")
            self._mutex_handle = None

    def acquire(self) -> bool:

        try:
            if sys.platform == "win32" and not self._acquire_windows_mutex():
                return False

            self._lock_handle = os.open(
                str(self.lock_file_path), os.O_CREAT | os.O_RDWR
            )

            if sys.platform == "win32":
                import msvcrt

                try:
                    msvcrt.locking(self._lock_handle, msvcrt.LK_NBLCK, 1)
                except OSError:
                    os.close(self._lock_handle)
                    self._lock_handle = None
                    self._release_windows_mutex()
                    return False
            else:
                import fcntl  # pylint: disable=import-error

                try:
                    fcntl.flock(self._lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    os.close(self._lock_handle)
                    self._lock_handle = None
                    return False

            atexit.register(self.release)
            return True

        except Exception as e:  # noqa: BLE001
            self._release_windows_mutex()
            print(f"Warning: Could not create lock file: {e}")
            return True

    def release(self) -> None:

        if self._lock_handle is not None:
            try:
                if sys.platform == "win32":
                    import msvcrt

                    msvcrt.locking(self._lock_handle, msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl  # pylint: disable=import-error

                    fcntl.flock(self._lock_handle, fcntl.LOCK_UN)
                os.close(self._lock_handle)
            except Exception:  # noqa: BLE001
                self.logger.warning("Failed to release lock")
            self._lock_handle = None

        self._release_windows_mutex()


RELOAD_EXIT_CODE = 42
ALREADY_RUNNING_EXIT_CODE = 3
EXIT_THREAD_GRACE_SECONDS = 8.0
SHUTDOWN_COMPLETION_SECONDS = 20.0
MARKET_SUPERVISION_SECONDS = 1.0
MARKET_STOP_GRACE_SECONDS = 10.0
MARKET_STOP_DRAIN_SECONDS = 12.0


class CompositionRoot(ProvisioningMixin):
    def __init__(self):
        self.config = config
        self.console = Console(color_system="auto")
        self.logger = Logger(
            logger_name="Bot", logger_debug=config.LOGGER_DEBUG, console=self.console
        )
        self.logger.install_crash_handler()
        self.loop = None
        self.shutdown_manager: GracefulShutdownManager | None = None
        self.provider_session_store = ProviderSessionStore(
            Path(config.ROOT_DATA_DIR) / "provider_sessions.json", self.logger
        )
        self.provider_sessions: dict[tuple[str, str, str], str] = self.provider_session_store.snapshot()
        self.commandcode_pacer = CommandCodeRequestPacer()
        self._market_tasks: dict[asyncio.Task, CryptoTradingBot] = {}
        self._markets_stopped: asyncio.Event | None = None

    # pylint: disable=too-many-statements
    async def build_dependencies(self) -> dict:

        start_time = time.perf_counter()

        self.console.clear()
        project_root = Path(__file__).parent.resolve()
        self.console.print(build_startup_banner(project_root))
        self.console.print()
        self.console.rule("[dim]Initializing...[/]")
        self.console.print()

        progress = Progress(
            SpinnerColumn(spinner_name="dots12", style="cyan"),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(bar_width=None, style="blue", complete_style="green"),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            TimeElapsedColumn(),
            TimeRemainingColumn(elapsed_when_finished=True),
            console=self.console,
            expand=True,
        )

        with progress:
            task = progress.add_task(
                "[cyan]Stage 1/9 — Core infrastructure (exchanges, sessions)...",
                total=9,
            )

            self._init_directories()
            infra = await self._provision_infrastructure()
            progress.update(task, completed=1)

            progress.update(
                task, description="[cyan]Stage 2/9 — Helper utilities & parsers..."
            )
            utils = self._provision_utilities()
            progress.update(task, completed=2)

            progress.update(
                task,
                description="[cyan]Stage 3/9 — Market data platforms (CoinGecko, DeFiLlama, CCXT)...",
            )
            apis = await self._provision_platforms(infra)
            progress.update(task, completed=3)

            progress.update(
                task, description="[cyan]Stage 4/9 — RAG news engine & taxonomy..."
            )
            rag = await self._provision_rag_layer(infra, apis, utils)
            progress.update(task, completed=4)

            progress.update(
                task, description="[cyan]Stage 5/9 — Resolving markets (pair, timeframe, exchange)..."
            )
            registry, resolved = await self._resolve_markets(infra["exchange_manager"])
            shared = {
                "cost_storage": CostStorage(
                    file_path=os.path.join(self.config.ROOT_DATA_DIR, "trading", "api_costs.json")
                ),
                "market_data_cache": MarketDataSnapshotCache(),
                "shared_market_data_keys": self._shared_market_data_keys(resolved),
            }
            progress.update(task, completed=5)

            progress.update(
                task, description="[cyan]Stage 6/9 — Notification channels (Discord)..."
            )
            notifiers = await self._provision_notifiers(utils)
            progress.update(task, completed=6)

            progress.update(
                task,
                description=f"[cyan]Stage 7/9 — {len(resolved)} market(s): models, analysis, brain, risk...",
            )
            markets = []
            for spec, market_id in resolved:
                market = await self._provision_market(
                    spec, registry.market_dir(market_id), infra, apis, rag, shared
                )
                config = market["config"]
                market.update(
                    spec=spec,
                    market_id=market_id,
                    notifier=notifiers["notifier"].with_config(config),
                    executor_handler=ExecutorHandler(
                        persistence=market["trading"]["persistence"],
                        config=config,
                        logger=self.logger,
                    ),
                )
                markets.append(market)
            progress.update(task, completed=7)

            progress.update(
                task, description="[green]Stage 8/9 — Dashboard server..."
            )
            dashboard = self._provision_dashboard_layer(infra, markets, shared["cost_storage"])
            progress.update(task, completed=8)
            progress.update(task, description="[green]Stage 9/9 — Ready", completed=9)

        end_time = time.perf_counter()
        init_duration = end_time - start_time
        self.logger.info(
            "All 9 provisioning stages initialized successfully in %.2f seconds",
            init_duration,
        )

        self._display_startup_summary(apis, rag, markets, init_duration)

        return {
            "process": {
                "exchange_manager": infra["exchange_manager"],
                "keyboard_handler": infra["keyboard_handler"],
                "http_session": infra["session"],
                "rag_engine": rag,
                "coingecko_api": apis["coingecko"],
                "market_api": apis["market"],
                "alternative_me_api": apis["alternative_me"],
                "discord_task": notifiers["task"],
                "registry": registry,
                "dashboard_server": dashboard["dashboard_server"],
            },
            "markets": markets,
            "dashboard": dashboard,
        }

    async def run_async(self):


        def _asyncio_exception_handler(_loop, context):
            if self.shutdown_manager and self.shutdown_manager.is_shutting_down:
                return
            if _loop.is_closed():
                return

            exc = context.get("exception")
            msg = context.get("message", "Unknown asyncio error")
            if exc is not None:
                if isinstance(exc, KeyboardInterrupt):
                    self.logger.debug("Asyncio task KeyboardInterrupt: %s", msg)
                    return
                self.logger.error("Asyncio unhandled exception: %s", msg, exc_info=exc)
            else:
                self.logger.error("Asyncio error: %s", msg)

        if self.loop:
            self.loop.set_exception_handler(_asyncio_exception_handler)

        dependencies = await self.build_dependencies()
        process = dependencies["process"]
        dashboard_server = process["dashboard_server"]
        bots = [
            self._build_bot(market, process, index)
            for index, market in enumerate(dependencies["markets"])
        ]
        self._wire_settings_desk(dashboard_server, process["registry"], bots)

        try:
            self._markets_stopped = asyncio.Event()
            if self.shutdown_manager:
                self.shutdown_manager.register_shutdown_callback(self._wait_for_markets_to_stop)
            for bot in bots:
                await bot.initialize()
            primary = bots[0]
            primary.register_process_shutdown()
            primary.start_keyboard(force_analysis=len(bots) == 1)

            dashboard_running = False

            async def _toggle_dashboard():
                nonlocal dashboard_running
                if not dashboard_server:
                    return
                if dashboard_running:
                    self.logger.info("Dashboard: stopping (kill switch)...")
                    await dashboard_server.stop()
                    dashboard_running = False
                    self.logger.info("Dashboard stopped. Press 'd' to restart.")
                else:
                    self.logger.info("Dashboard: starting...")
                    await dashboard_server.start()
                    dashboard_running = True
                    self.logger.info(
                        "Dashboard live at http://localhost:%s",
                        self.config.DASHBOARD_PORT,
                    )

            primary.keyboard_handler.register_command(
                "d", _toggle_dashboard, "Toggle dashboard on/off"
            )
            primary.keyboard_handler.register_command(
                "R",
                lambda: self._reload_from_keyboard(process["registry"], primary),
                "Reload (in-place restart)",
            )

            if dashboard_server and self.config.DASHBOARD_ENABLED:
                await dashboard_server.start()
                dashboard_running = True
            elif not self.config.DASHBOARD_ENABLED:
                self.logger.info("Dashboard disabled (config). Press 'd' to start it.")

            if dashboard_server and self.shutdown_manager:
                self.shutdown_manager.register_shutdown_callback(dashboard_server.stop)

            if dashboard_server:
                dashboard_server.reload_requester = primary.request_reload

            await self._run_markets(bots)

        except asyncio.CancelledError:
            self.logger.info("Trading cancelled, shutting down...")
        finally:
            if dashboard_server:
                await dashboard_server.stop()

    def _build_bot(self, market: dict, process: dict, index: int) -> CryptoTradingBot:

        config = market["config"]
        trading = market["trading"]
        if config.EXECUTOR_API_ENABLED and config.EXCHANGE_SANDBOX:
            self.logger.warning(
                "SANDBOX MARKET DATA + EXECUTOR: the bot reads the TESTNET book, so the "
                "real-market exit check evaluates testnet prices and the exchange backstop "
                "is the only protection against a venue-only move. Set [exchanges] "
                "sandbox = false to keep the real stop."
            )

        def _create_position_monitor(bot: CryptoTradingBot) -> PositionStatusMonitor:
            return PositionStatusMonitor(
                logger=self.logger,
                config=config,
                persistence=trading["persistence"],
                trading_strategy=trading["strategy"],
                exit_monitor=trading["exit_monitor"],
                notifier=market["notifier"],
                active_tasks=bot.active_tasks,
                is_running=lambda: bot.running,
                fetch_current_ticker=bot.fetch_current_ticker,
                interruptible_sleep=bot.interruptible_sleep,
                get_symbol=lambda: bot.current_symbol,
                manages_exits=lambda: not config.EXECUTOR_API_ENABLED,
                reconcile_position=trading["strategy"].reconcile_local_position,
                reconcile_interval_seconds=config.RECONCILE_INTERVAL_SECONDS,
                stream_price_max_age_seconds=config.STREAM_PRICE_MAX_AGE_SECONDS,
                reference_exits_enabled=trading["strategy"].executor_query_available,
                reference_exit_check_seconds=config.REFERENCE_EXIT_CHECK_SECONDS,
                forward_local_close=bot.forward_local_exit_request,
                forward_local_update=bot.forward_local_update_request,
                reference_take_profit_price=bot.reference_take_profit_price,
                latest_market_print=bot.latest_market_print,
                on_position_closed=bot.publish_trade_closed,
            )

        bot = CryptoTradingBot(
            BotServices(
                logger=self.logger,
                config=config,
                shutdown_manager=self.shutdown_manager,
                exchange_manager=process["exchange_manager"],
                market_analyzer=market["analyzer"]["engine"],
                trading_strategy=trading["strategy"],
                discord_notifier=market["notifier"],
                keyboard_handler=process["keyboard_handler"],
                rag_engine=process["rag_engine"],
                coingecko_api=process["coingecko_api"],
                market_api=process["market_api"],
                alternative_me_api=process["alternative_me_api"],
                http_session=process["http_session"],
                persistence=trading["persistence"],
                model_manager=market["models"]["manager"],
                brain_service=trading["brain_service"],
                statistics_service=trading["statistics_service"],
                memory_service=trading["memory_service"],
                exit_monitor=trading["exit_monitor"],
                executor_handler=market["executor_handler"],
                ev_formatter=market["analyzer"]["ev_formatter"],
                dashboard_state=market.get("dashboard_state"),
                discord_task=process["discord_task"] if index == 0 else None,
                position_monitor_factory=_create_position_monitor,
                force_analysis_event=market.get("force_analysis_event"),
                market_data_cache=market.get("market_data_cache"),
            )
        )
        if bot.dashboard_state is not None:
            bot.dashboard_state.lifecycle_provider = bot.lifecycle_snapshot
        return bot

    @staticmethod
    def _wire_settings_desk(dashboard_server, registry: MarketRegistry, bots: list[CryptoTradingBot]) -> None:

        if dashboard_server is None:
            return

        def market_guard(candidate: Config) -> str | None:
            return CompositionRoot._market_change_blocker(registry, candidate)

        def active_markets() -> list[dict]:
            return [
                {
                    "market_id": bot.config.MARKET.market_id(bot.config.MARKET_TYPE, bot.config.EXCHANGE_SANDBOX),
                    "pair": bot.config.CRYPTO_PAIR,
                    "timeframe": bot.config.TIMEFRAME,
                    "exchange": bot.config.MARKET.exchange,
                    "provider": bot.config.PROVIDER,
                    "strategy_profile": bot.config.STRATEGY_PROFILE,
                    "running": bot.running,
                }
                for bot in bots
            ]

        dashboard_server.market_guard = market_guard
        dashboard_server.active_markets_provider = active_markets

    @staticmethod
    def _market_change_blocker(registry: MarketRegistry, candidate: Config) -> str | None:

        profile_blocker = CompositionRoot._strategy_profile_blocker(candidate)
        if profile_blocker is not None:
            return profile_blocker
        target = MarketRegistry(
            candidate.ROOT_DATA_DIR, candidate.MARKET_TYPE, candidate.EXCHANGE_SANDBOX, candidate.SUPPORTED_EXCHANGES
        )
        blockers = registry.removal_blockers(candidate.MARKETS, target)
        if not blockers:
            return None
        return "Open position on a market the change removes: " + "; ".join(blockers)

    @staticmethod
    def _strategy_profile_blocker(candidate: Config) -> str | None:

        if not candidate.EXECUTOR_API_ENABLED:
            return None
        paper_only = [spec.label() for spec in candidate.MARKETS if spec.is_paper_only]
        if not paper_only:
            return None
        return (
            "strategy profiles classic, current, minimal+, minimal are paper mode only while [executor_api] "
            "enabled = true: " + "; ".join(paper_only)
        )

    async def _reload_from_keyboard(self, registry: MarketRegistry, primary: CryptoTradingBot) -> None:

        try:
            candidate = await asyncio.to_thread(Config)
        except Exception as exc:  # noqa: BLE001 - any loader failure means the restart would not start
            self.logger.warning("Reload refused: the configuration on disk is invalid: %s", exc)
            return
        reason = self._market_change_blocker(registry, candidate) or primary.request_reload()
        if reason is not None:
            self.logger.warning("Reload refused: %s", reason)

    async def _run_markets(self, bots: list[CryptoTradingBot]) -> None:

        pending = {
            asyncio.create_task(self._run_market(bot)): bot for bot in bots
        }
        self._market_tasks = dict(pending)
        failure: BaseException | None = None
        stop_requested_at: float | None = None
        busy_tasks_cancelled = False
        try:
            while pending:
                done, _ = await asyncio.wait(
                    pending, timeout=MARKET_SUPERVISION_SECONDS, return_when=asyncio.FIRST_COMPLETED
                )
                for task in done:
                    bot = pending.pop(task)
                    if task.cancelled():
                        continue
                    error = task.exception()
                    if error is None:
                        continue
                    bot.running = False
                    with MarketLogContext.bind(MarketLogContext.identity(bot.config)):
                        self.logger.error(
                            "Market %s stopped with an error: %s", bot.config.MARKET.label(), error, exc_info=error
                        )
                    failure = failure or error
                if self.shutdown_manager is not None:
                    stopping = (
                        self.shutdown_manager.reload_requested
                        or self.shutdown_manager.is_shutting_down
                    )
                    if stopping:
                        for bot in pending.values():
                            bot.running = False
                        if stop_requested_at is None:
                            stop_requested_at = time.monotonic()
                        elif (
                            not busy_tasks_cancelled
                            and time.monotonic() - stop_requested_at >= MARKET_STOP_GRACE_SECONDS
                        ):
                            self.logger.warning(
                                "Markets did not stop within %.0f s; cancelling %d task(s)",
                                MARKET_STOP_GRACE_SECONDS,
                                len(pending),
                            )
                            for task in pending:
                                task.cancel()
                            busy_tasks_cancelled = True
        finally:
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
            self._market_tasks = {}
            if self._markets_stopped is not None:
                self._markets_stopped.set()
        if failure is not None and not (self.shutdown_manager and self.shutdown_manager.reload_requested):
            raise failure

    async def _wait_for_markets_to_stop(self) -> None:

        event = self._markets_stopped
        if event is None or not self._market_tasks:
            return
        self.logger.info(
            "Waiting for %d market(s) to finish the current step...", len(self._market_tasks)
        )
        try:
            await asyncio.wait_for(event.wait(), timeout=MARKET_STOP_DRAIN_SECONDS)
        except TimeoutError:
            self.logger.warning(
                "Markets still running %.0f s after the stop request", MARKET_STOP_DRAIN_SECONDS
            )

    @staticmethod
    async def _run_market(bot: CryptoTradingBot) -> None:
        with MarketLogContext.bind(MarketLogContext.identity(bot.config)):
            await bot.run(bot.config.CRYPTO_PAIR, bot.config.TIMEFRAME)

    def start(self) -> int:

        single_instance_lock = SingleInstanceLock(logger=self.logger)

        if not single_instance_lock.acquire():
            shown = show_error_dialog(
                "Crypto Trading Bot",
                "Another instance of Crypto Trading Bot is already running.",
            )
            if not shown:
                print("Another instance of Crypto Trading Bot is already running.")
            sys.exit(ALREADY_RUNNING_EXIT_CODE)

        if sys.platform == "win32":
            try:
                sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[reportAttributeAccessIssue]
                sys.stderr.reconfigure(encoding="utf-8")  # type: ignore[reportAttributeAccessIssue]
            except Exception:  # noqa: S110, BLE001
                pass
            asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())
            self.loop = asyncio.SelectorEventLoop()
        else:
            self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)

        self.shutdown_manager = GracefulShutdownManager(
            self.loop,
            logger=self.logger,
        )
        self.shutdown_manager.setup_signal_handlers()

        exit_code = 0
        try:
            while True:
                try:
                    self.loop.run_until_complete(self.run_async())
                    break
                except KeyboardInterrupt:
                    print("\nKeyboardInterrupt received.")
                    if not GracefulShutdownManager.show_exit_confirmation():
                        print("Shutdown cancelled. Continuing operation...")
                        continue
                    self.loop.run_until_complete(
                        self.shutdown_manager.shutdown_gracefully()
                    )
                    break
                except Exception:
                    self.logger.exception(
                        "Unhandled exception in main loop — shutting down"
                    )
                    exit_code = 1
                    self.loop.run_until_complete(
                        self.shutdown_manager.shutdown_gracefully()
                    )
                    break

            self.loop.run_until_complete(self._finish_pending_shutdown())
            if self.shutdown_manager.reload_requested:
                self.logger.info(
                    "Reload requested - completing graceful shutdown for in-place restart..."
                )
                try:
                    self.loop.run_until_complete(
                        self.shutdown_manager.shutdown_gracefully()
                    )
                except Exception as exc:  # noqa: BLE001
                    self.logger.error("Error during reload shutdown: %s", exc)
                exit_code = RELOAD_EXIT_CODE
        finally:
            try:
                if not self.loop.is_closed():
                    self.loop.close()
            except Exception as e:  # noqa: BLE001
                self.logger.error("Error closing event loop: %s", e)

        self._arm_exit_diagnostics()
        self._finish_exit(exit_code)

        return exit_code

    async def _finish_pending_shutdown(self) -> None:

        if not self.shutdown_manager or not self.shutdown_manager.is_shutting_down:
            return
        if not await self.shutdown_manager.wait_for_shutdown(SHUTDOWN_COMPLETION_SECONDS):
            self.logger.warning(
                "Shutdown callbacks did not finish within %.0f s",
                SHUTDOWN_COMPLETION_SECONDS,
            )

    def _arm_exit_diagnostics(self) -> None:

        handle = self._open_exit_diag()
        if handle is None:
            return
        handle.write(
            f"{datetime.now(UTC).isoformat(timespec='seconds')} exit armed; "
            f"threads: {self._describe_threads(threading.enumerate())}\n"
        )
        handle.flush()
        faulthandler.enable(file=handle)
        faulthandler.dump_traceback_later(15, repeat=True)

    def _finish_exit(self, exit_code: int) -> None:

        deadline = time.monotonic() + EXIT_THREAD_GRACE_SECONDS
        while time.monotonic() < deadline and self._live_threads():
            time.sleep(0.1)
        stuck = self._live_threads()
        if not stuck:
            return
        names = self._describe_threads(stuck)
        self.logger.warning(
            "Exit forced after %.0f s; threads still running: %s",
            EXIT_THREAD_GRACE_SECONDS, names,
        )
        handle = self._open_exit_diag()
        if handle is not None:
            handle.write(
                f"{datetime.now(UTC).isoformat(timespec='seconds')} forced exit; threads: {names}\n"
            )
            faulthandler.dump_traceback(file=handle, all_threads=True)
            handle.flush()
        logging.shutdown()
        os._exit(exit_code)

    @staticmethod
    def _live_threads() -> list[threading.Thread]:

        main = threading.main_thread()
        return [t for t in threading.enumerate() if t is not main and not t.daemon]

    @staticmethod
    def _describe_threads(threads) -> str:

        return ", ".join(f"{t.name}{'*' if t.daemon else ''}" for t in threads)

    @staticmethod
    def _open_exit_diag() -> TextIO | None:

        try:
            return open(Path(config.LOG_DIR) / "exit_diag.log", "a", encoding="utf-8")
        except OSError:
            return None


if __name__ == "__main__":
    try:
        exit_code = CompositionRoot().start()
    except BaseException:
        import traceback

        print("\n" + "=" * 60)
        print("FATAL: Unhandled exception — copy this error and press Enter")
        print("=" * 60)
        traceback.print_exc()
        print("=" * 60)
        try:
            input("Press Enter to close...")
        except (EOFError, KeyboardInterrupt):
            pass
        raise
    sys.exit(exit_code)
