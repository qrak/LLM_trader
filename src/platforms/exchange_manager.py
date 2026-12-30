
import asyncio
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, ClassVar

import ccxt.async_support as ccxt

from src.logger.logger import Logger

if TYPE_CHECKING:
    from src.config.loader import Config


class ExchangeManager:
    DEFAULT_TYPES: ClassVar[dict[str, str]] = {"spot": "spot", "futures": "swap"}

    def __init__(self, logger: Logger, config: "Config"):



        self.logger = logger
        self.config = config
        self.exchanges: dict[str, ccxt.Exchange] = {}
        self.symbols_by_exchange: dict[str, set[str]] = {}
        self.exchange_last_loaded: dict[str, datetime] = {}
        self._load_failures: dict[str, int] = {}
        self._last_errors: dict[str, str] = {}
        self._load_locks: dict[str, asyncio.Lock] = {}
        self._update_task: asyncio.Task | None = None
        self._shutdown_in_progress = False
        market_type = str(self.config.MARKET_TYPE).lower().strip()
        default_type = self.DEFAULT_TYPES.get(market_type)
        if default_type is None:
            raise ValueError(f"[general] market_type {market_type!r} is not spot or futures")
        self.exchange_config: dict[str, Any] = {
            "enableRateLimit": True,
            "options": {"defaultType": default_type}
        }
        self.exchange_names = self.config.SUPPORTED_EXCHANGES

    async def initialize(self) -> None:

        self.logger.debug("Initializing ExchangeManager with lazy loading")

        self._update_task = asyncio.create_task(self._periodic_update())
        self._update_task.add_done_callback(self._handle_update_task_done)

    def _handle_update_task_done(self, task):
        if task.exception() and not self._shutdown_in_progress:
            self.logger.error("Periodic update task failed: %s", task.exception())

    async def shutdown(self) -> None:

        self._shutdown_in_progress = True

        if self._update_task:
            self.logger.info("Cancelling periodic update task")
            self._update_task.cancel()
            try:
                await self._update_task
            except asyncio.CancelledError:
                pass
            except Exception:
                self.logger.exception("Error during update task cancellation")
            finally:
                self._update_task = None

        self.logger.info("Closing exchange connections")
        for exchange_id, exchange in list(self.exchanges.items()):
            try:
                await exchange.close()
                self.logger.debug("Closed %s connection", exchange_id)
            except Exception as e:  # noqa: BLE001
                self.logger.error("Error closing %s connection: %s", exchange_id, e)

        self.exchanges.clear()
        self.symbols_by_exchange.clear()
        self.exchange_last_loaded.clear()
        self.logger.info("ExchangeManager shutdown complete")

    async def _load_exchange(self, exchange_id: str) -> ccxt.Exchange | None:

        if self._shutdown_in_progress:
            return None

        self.logger.debug("Loading %s markets", exchange_id)
        exchange_class = ccxt.__dict__.get(exchange_id)
        if exchange_class is None:
            self.logger.error("Exchange %s is not a ccxt id — skipped", exchange_id)
            return None
        exchange = None
        try:
            exchange_config = self.exchange_config.copy()

            exchange = exchange_class(exchange_config)

            if self.config.EXCHANGE_SANDBOX:
                try:
                    exchange.set_sandbox_mode(True)
                    self.logger.info("Sandbox mode enabled for %s - market data from the testnet", exchange_id)
                except Exception as e:  # noqa: BLE001 - not every exchange has testnet URLs
                    self.logger.warning("Sandbox mode unavailable for %s: %s", exchange_id, e)

            await exchange.load_markets()
            if self._shutdown_in_progress:
                await exchange.close()
                return None

            self.exchanges[exchange_id] = exchange
            self.symbols_by_exchange[exchange_id] = set(exchange.symbols)
            self.exchange_last_loaded[exchange_id] = datetime.now(UTC)
            self._note_exchange_success(exchange_id)
            self.logger.debug("Loaded %s with %s symbols", exchange_id, len(exchange.symbols))

            return exchange
        except Exception as e:  # noqa: BLE001
            self._note_exchange_failure(exchange_id, e)
            if exchange is not None:
                try:
                    await exchange.close()
                except Exception as close_error:  # noqa: BLE001
                    self.logger.debug("Error closing unreachable %s: %s", exchange_id, close_error)
            return None

    def _note_exchange_success(self, exchange_id: str) -> None:

        failures = self._load_failures.pop(exchange_id, 0)
        self._last_errors.pop(exchange_id, None)
        if failures:
            self.logger.info(
                "Exchange %s reachable again after %d failed attempt(s)", exchange_id, failures
            )

    def _note_exchange_failure(self, exchange_id: str, error: Exception) -> None:

        failures = self._load_failures.get(exchange_id, 0) + 1
        self._load_failures[exchange_id] = failures
        self._last_errors[exchange_id] = str(error) or type(error).__name__
        log = (
            self.logger.error if failures == 1 or failures % 10 == 0 else self.logger.debug
        )
        log("Failed to load %s markets (attempt %d): %s", exchange_id, failures, error)

    def _load_lock(self, exchange_id: str) -> asyncio.Lock:

        return self._load_locks.setdefault(exchange_id, asyncio.Lock())

    async def _ensure_exchange_loaded(self, exchange_id: str) -> ccxt.Exchange | None:

        async with self._load_lock(exchange_id):
            if exchange_id in self.exchanges:
                last_loaded = self.exchange_last_loaded.get(exchange_id)
                age = (datetime.now(UTC) - last_loaded).total_seconds() if last_loaded else None
                if age is not None and age < self.config.MARKET_REFRESH_HOURS * 3600:
                    return self.exchanges[exchange_id]
                self.logger.info("Refreshing %s markets (last loaded: %s)", exchange_id, last_loaded)
                await self._refresh_exchange_markets(exchange_id)
                return self.exchanges.get(exchange_id)
            return await self._load_exchange(exchange_id)

    async def _refresh_exchange_markets(self, exchange_id: str) -> None:

        if exchange_id not in self.exchanges:
            return

        exchange = self.exchanges[exchange_id]
        try:
            self.logger.debug("Refreshing %s markets", exchange_id)
            await exchange.load_markets(reload=True)
            self.symbols_by_exchange[exchange_id] = set(exchange.symbols)
            self.exchange_last_loaded[exchange_id] = datetime.now(UTC)
            self.logger.info("Refreshed %s with %s symbols", exchange_id, len(exchange.symbols))
        except Exception as e:  # noqa: BLE001
            self.logger.error("Failed to refresh %s markets: %s", exchange_id, e)
            try:
                try:
                    await exchange.close()
                except Exception as e_close:  # noqa: BLE001
                    self.logger.warning("Error closing old %s connection: %s", exchange_id, e_close)

                new_exchange = await self._load_exchange(exchange_id)
                if not new_exchange:
                    self.exchanges.pop(exchange_id, None)
                    self.symbols_by_exchange.pop(exchange_id, None)
                    self.exchange_last_loaded.pop(exchange_id, None)
            except Exception as reconnect_err:  # noqa: BLE001
                self.logger.error("Failed to reconnect to %s: %s", exchange_id, reconnect_err)
                self.exchanges.pop(exchange_id, None)
                self.symbols_by_exchange.pop(exchange_id, None)
                self.exchange_last_loaded.pop(exchange_id, None)

    async def _periodic_update(self) -> None:

        while not self._shutdown_in_progress:
            try:
                loaded_exchanges = list(self.exchanges.keys())
                if loaded_exchanges:
                    self.logger.info("Checking %s loaded exchanges for periodic refresh", len(loaded_exchanges))

                    for exchange_id in loaded_exchanges:
                        async with self._load_lock(exchange_id):
                            await self._refresh_exchange_markets(exchange_id)

                sleep_hours = self.config.MARKET_REFRESH_HOURS
                self.logger.debug("Next periodic update in %s hours", sleep_hours)
                await asyncio.sleep(sleep_hours * 3600)

            except asyncio.CancelledError:
                break
            except Exception as e:  # noqa: BLE001
                self.logger.error("Error in periodic update: %s", e)
                await asyncio.sleep(300)

    async def find_symbol_exchange(self, symbol: str) -> tuple[ccxt.Exchange | None, str | None]:

        for exchange_id in self.exchange_names:
            try:
                if exchange_id in self.symbols_by_exchange and symbol in self.symbols_by_exchange[exchange_id]:
                    exchange = self.exchanges.get(exchange_id)
                    if exchange:
                        self.logger.debug("Found %s in cached %s markets", symbol, exchange_id)
                        return exchange, exchange_id

                exchange = await self._ensure_exchange_loaded(exchange_id)
                if exchange and exchange_id in self.symbols_by_exchange:  # noqa: SIM102
                    if symbol in self.symbols_by_exchange[exchange_id]:
                        self.logger.info("Found %s on %s", symbol, exchange_id)
                        return exchange, exchange_id

            except Exception as e:  # noqa: BLE001
                self.logger.error("Error checking %s for symbol %s: %s", exchange_id, symbol, e)
                continue

        self.logger.warning("Symbol %s not found on any supported exchange", symbol)
        return None, None

    async def find_symbol_on(self, exchange_id: str, symbol: str) -> ccxt.Exchange | None:

        try:
            exchange = await self._ensure_exchange_loaded(exchange_id)
        except Exception as e:  # noqa: BLE001
            self.logger.error("Error loading %s for symbol %s: %s", exchange_id, symbol, e)
            return None
        if exchange is not None and symbol in self.symbols_by_exchange.get(exchange_id, set()):
            return exchange
        return None

    def unavailable_reason(self, exchange_id: str) -> str:

        return str(self._last_errors.get(exchange_id) or "")

    def get_all_symbols(self) -> set[str]:

        all_symbols = set()
        for symbols in self.symbols_by_exchange.values():
            all_symbols.update(symbols)
        return all_symbols

    async def ensure_symbols_loaded(self) -> None:

        if self.symbols_by_exchange:
            return
        for exchange_id in self.exchange_names:
            if await self._ensure_exchange_loaded(exchange_id) is not None:
                return
