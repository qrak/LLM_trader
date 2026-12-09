
import asyncio
import json
import os
from datetime import datetime, timedelta, timezone
from os.path import exists, getsize
from typing import Any

from aiohttp_client_cache.backends.sqlite import (
    SQLiteBackend,
)
from aiohttp_client_cache.session import (
    CachedSession,
)

from src.logger.logger import Logger
from src.utils.data_utils import atomic_write_json
from src.utils.decorators import retry_async


class CoinGeckoAPI:
    SOURCE_STALE_AFTER_HOURS = 6.0
    COINS_LIST_URL = "https://api.coingecko.com/api/v3/coins/list"
    COINS_MARKETS_URL = "https://api.coingecko.com/api/v3/coins/markets"
    GLOBAL_DEFI_URL = "https://api.coingecko.com/api/v3/global/decentralized_finance_defi"
    CANONICAL_IDS: dict[str, str] = {  # noqa: RUF012
        "btc": "bitcoin",
        "eth": "ethereum",
        "usdt": "tether",
        "xrp": "ripple",
        "bnb": "binancecoin",
        "sol": "solana",
        "usdc": "usd-coin",
        "steth": "staked-ether",
        "doge": "dogecoin",
        "trx": "tron",
        "ada": "cardano",
        "avax": "avalanche-2",
        "shib": "shiba-inu",
        "link": "chainlink",
        "dot": "polkadot",
        "matic": "matic-network",
        "ltc": "litecoin",
        "dai": "dai",
        "uni": "uniswap",
    }

    def __init__(
        self,
        logger: Logger,
        cache_backend: SQLiteBackend | None = None,
        cache_dir: str = "data/market_data",
        api_key: str | None = None,
        update_interval_hours: int = 24,
        global_api_url: str = "https://api.coingecko.com/api/v3/global"
    ) -> None:
        self.cache_backend = cache_backend
        self.session: CachedSession | None = None
        self.symbol_to_id_map: dict[str, list[dict[str, str]]] = {}
        self.logger = logger
        self.cache_dir = cache_dir
        self.coingecko_cache_file = os.path.join(self.cache_dir, "coingecko_global.json")
        self.update_interval = timedelta(hours=update_interval_hours)
        self.last_update: datetime | None = None
        self.api_key = api_key
        self.global_api_url = global_api_url
        self._file_lock = asyncio.Lock()
        self._expiry_warned: set[str] = set()

        os.makedirs(self.cache_dir, exist_ok=True)

    async def initialize(self) -> None:

        try:
            if self.session:
                await self.session.close()

            self.session = CachedSession(cache=self.cache_backend)

            if self.api_key:
                self.session.headers.update({
                    "x-cg-demo-api-key": self.api_key
                })
                self.logger.debug("Added CoinGecko API key to session headers")

            coins = await self._fetch_all_coins()
            if coins:
                self._update_symbol_map(coins)
                self.logger.debug("Loaded %s unique symbols from coingecko.", len(self.symbol_to_id_map))
                self._log_cache_info()
        except Exception as e:  # noqa: BLE001
            self.logger.error("Error initializing coin mappings: %s", e)
            self.symbol_to_id_map = {}

        if os.path.exists(self.coingecko_cache_file):
            try:
                cached_data = await self._read_cache_file()
                if cached_data and "timestamp" in cached_data:
                    loaded_time = datetime.fromisoformat(cached_data["timestamp"])
                    if loaded_time.tzinfo is None:
                        loaded_time = loaded_time.replace(tzinfo=timezone.utc)
                    self.last_update = loaded_time
                    self.logger.debug("Loaded CoinGecko cache from %s", self.last_update.isoformat())
            except Exception as e:  # noqa: BLE001
                self.logger.error("Error loading CoinGecko cache: %s", e)

    async def _read_cache_file(self) -> dict[str, Any] | None:

        try:
            async with self._file_lock:
                loop = asyncio.get_running_loop()
                return await loop.run_in_executor(None, self._read_json_sync)
        except Exception as e:  # noqa: BLE001
            self.logger.error("Error reading cache file: %s", e)
            return None

    def _read_json_sync(self) -> dict[str, Any]:

        with open(self.coingecko_cache_file, encoding="utf-8") as f:
            return json.load(f)

    async def _write_cache_file(self, data: dict[str, Any]) -> None:

        try:
            async with self._file_lock:
                loop = asyncio.get_running_loop()
                await loop.run_in_executor(None, self._write_json_sync, data)
        except Exception as e:  # noqa: BLE001
            self.logger.error("Error writing cache file: %s", e)

    def _write_json_sync(self, data: dict[str, Any]) -> None:

        atomic_write_json(self.coingecko_cache_file, data, ensure_ascii=False)

    def coin_name(self, symbol: str) -> str | None:

        candidates = self.symbol_to_id_map.get(str(symbol).upper(), [])
        canonical_id = self.CANONICAL_IDS.get(str(symbol).lower())
        if canonical_id:
            return next((coin["name"] for coin in candidates if coin["id"] == canonical_id), None)
        if len(candidates) == 1:
            return candidates[0]["name"]
        return None

    def _get_dominance_coin_ids(self, dominance_data: dict[str, float] | None = None) -> list[str]:

        symbol_to_id = self.CANONICAL_IDS

        if dominance_data:
            coin_ids = []
            for symbol in dominance_data:
                symbol_lower = symbol.lower()
                if symbol_lower in symbol_to_id:
                    coin_ids.append(symbol_to_id[symbol_lower])
            return coin_ids if coin_ids else list(symbol_to_id.values())[:10]

        return list(symbol_to_id.values())[:10]

    async def get_top_coins_by_dominance(
        self, dominance_coins: list[str]
    ) -> list[dict[str, Any]]:

        if not dominance_coins:
            return []

        if not self.session:
            self.session = CachedSession(cache=self.cache_backend)

        ids_str = ",".join(dominance_coins)
        params = {
            "vs_currency": "usd",
            "ids": ids_str,
            "order": "market_cap_desc",
            "per_page": 100,
            "page": 1,
            "sparkline": "false",
            "price_change_percentage": "1h,24h,7d",
            "precision": "full"
        }

        try:
            async with self.session.get(
                self.COINS_MARKETS_URL,
                params=params,
                expire_after=0
            ) as response:
                self._warn_if_response_has_no_expiry(response, "coins/markets")
                if response.status == 200:
                    return await response.json()
                self.logger.error("Failed to fetch coins/markets. Status: %s", response.status)
                return []
        except Exception as e:  # noqa: BLE001
            self.logger.error("Error fetching coins/markets: %s", e)
            return []

    async def get_defi_market_data(self) -> dict[str, Any]:

        if not self.session:
            self.session = CachedSession(cache=self.cache_backend)

        try:
            async with self.session.get(self.GLOBAL_DEFI_URL, expire_after=0) as response:
                self._warn_if_response_has_no_expiry(response, "global/decentralized_finance_defi")
                if response.status == 200:
                    return await response.json()
                self.logger.error("Failed to fetch global/defi. Status: %s", response.status)
                return {}
        except Exception as e:  # noqa: BLE001
            self.logger.error("Error fetching DeFi data: %s", e)
            return {}

    @retry_async(max_retries=3, initial_delay=2, backoff_factor=2, max_delay=30)
    async def get_global_market_data(self, force_refresh: bool = False) -> dict[str, Any]:

        current_time = datetime.now(timezone.utc)

        if not force_refresh and self.last_update and \
           current_time - self.last_update < self.update_interval:
            try:
                cached_data = await self._read_cache_file()
                if cached_data and "data" in cached_data:
                    source_age = self._source_age_hours(cached_data)
                    if source_age is None or source_age <= self.SOURCE_STALE_AFTER_HOURS:
                        self.logger.debug("Using cached CoinGecko data from %s", self.last_update.isoformat())
                        data = cached_data["data"]
                        data["data_timestamp"] = cached_data.get("timestamp", current_time.isoformat())
                        return data
                    self.logger.debug(
                        "Cached CoinGecko data is %.1f h old, refetching instead of serving it", source_age
                    )
            except Exception as e:  # noqa: BLE001
                self.logger.warning("Failed to read cached data: %s", e)

        self.logger.debug("Fetching fresh CoinGecko global, top coins, and DeFi data")
        if not self.session:
            self.session = CachedSession(cache=self.cache_backend)

        global_data = await self._fetch_global()

        if isinstance(global_data, Exception):
            self.logger.error("Error fetching global data: %s", global_data)
            return await self._get_cached_global_data()

        processed_global = self._process_global_data(global_data)

        if not processed_global:
            self.logger.error("CoinGecko returned no usable global data — keeping previous cache")
            cached = await self._get_cached_global_data()
            return cached if cached else {}

        self._warn_if_source_data_is_stale(processed_global)

        dominance_data = processed_global.get("dominance", {})

        dominance_coin_ids = self._get_dominance_coin_ids(dominance_data)

        top_coins, defi_data = await asyncio.gather(
            self.get_top_coins_by_dominance(dominance_coin_ids),
            self.get_defi_market_data(),
            return_exceptions=True
        )

        processed_data = processed_global

        if top_coins and not isinstance(top_coins, Exception):
            processed_data["top_coins"] = top_coins
        elif isinstance(top_coins, Exception):
            self.logger.warning("Error fetching top coins: %s", top_coins)

        if defi_data and not isinstance(defi_data, Exception):
            defi_dict = defi_data.get("data", {})  # type: ignore[reportOptionalMemberAccess]
            if defi_dict:
                for key in ["defi_market_cap", "eth_market_cap", "defi_to_eth_ratio",
                           "trading_volume_24h", "defi_dominance"]:
                    if key in defi_dict and isinstance(defi_dict[key], str):
                        try:
                            defi_dict[key] = round(float(defi_dict[key]), 2)
                        except (ValueError, TypeError):
                            pass
            processed_data["defi"] = defi_dict
        elif isinstance(defi_data, Exception):
            self.logger.warning("Error fetching DeFi data: %s", defi_data)

        cache_data = {
            "timestamp": current_time.isoformat(),
            "data": processed_data
        }
        processed_data["data_timestamp"] = current_time.isoformat()
        await self._write_cache_file(cache_data)

        self.last_update = current_time
        self.logger.debug("Updated CoinGecko global data cache with top coins and DeFi metrics")
        return processed_data

    async def _fetch_global(self) -> dict[str, Any]:

        try:
            async with self.session.get(self.global_api_url, expire_after=0) as response:  # type: ignore[reportOptionalMemberAccess]
                self._warn_if_response_has_no_expiry(response, "global")
                if response.status == 200:
                    return await response.json()
                self.logger.error("Failed to fetch /global. Status: %s", response.status)
                return {}
        except Exception as e:  # noqa: BLE001
            self.logger.error("Error fetching /global: %s", e)
            return {}

    async def _get_cached_global_data(self) -> dict[str, Any]:

        try:
            if os.path.exists(self.coingecko_cache_file):
                cached_data = await self._read_cache_file()
                if cached_data and "data" in cached_data:
                    data = cached_data["data"]
                    data["data_timestamp"] = cached_data.get("timestamp", datetime.now(timezone.utc).isoformat())
                    source_age = self._source_age_hours(cached_data)
                    if source_age is not None and source_age > self.SOURCE_STALE_AFTER_HOURS:
                        self.logger.warning(
                            "Using cached CoinGecko global data %.1f h old as an outage fallback", source_age
                        )
                    else:
                        self.logger.warning("Using cached CoinGecko global data as fallback")
                    return data
        except Exception as e:  # noqa: BLE001
            self.logger.error("Error reading cached global data: %s", e)

        return {}

    def _process_global_data(self, api_data: dict[str, Any]) -> dict[str, Any]:

        if not api_data or "data" not in api_data:
            return {}

        data = api_data["data"]

        processed = {
            "market_cap": {
                "total_usd": data.get("total_market_cap", {}).get("usd", 0),
                "change_24h": data.get("market_cap_change_percentage_24h_usd", 0)
            },
            "volume": {
                "total_usd": data.get("total_volume", {}).get("usd", 0)
            },
            "dominance": data.get("market_cap_percentage", {}),
            "stats": {
                "active_coins": data.get("active_cryptocurrencies", 0),
                "active_markets": data.get("markets", 0)
            }
        }

        updated_at = data.get("updated_at")
        if updated_at:
            try:
                processed["source_updated_at"] = datetime.fromtimestamp(
                    int(updated_at), tz=timezone.utc
                ).isoformat()
            except (TypeError, ValueError, OverflowError, OSError):
                self.logger.warning("Unusable CoinGecko updated_at value: %r", updated_at)

        return processed

    async def _fetch_all_coins(self) -> list[dict[str, str]]:
        if not self.session:
            self.session = CachedSession(cache=self.cache_backend)

        async with self.session.get(self.COINS_LIST_URL) as response:
            self._warn_if_response_has_no_expiry(response, "coins/list")
            if response.status == 200:
                return await response.json()
            self.logger.error("Failed to fetch coin list. Status: %s", response.status)
            return []

    def _update_symbol_map(self, coins: list[dict[str, str]]) -> None:
        for coin in coins:
            symbol = coin["symbol"].upper()
            if symbol not in self.symbol_to_id_map:
                self.symbol_to_id_map[symbol] = []
            self.symbol_to_id_map[symbol].append({
                "id": coin["id"],
                "name": coin["name"],
                "image": ""
            })

    def _log_cache_info(self) -> None:
        cache_file_path = self.cache_backend.name  # type: ignore
        if exists(cache_file_path):
            cache_size = getsize(cache_file_path)
            cache_size_mb = cache_size / (1024 * 1024)
            self.logger.debug("Cache file size: %.2f MB", cache_size_mb)
        else:
            self.logger.debug("Cache file does not exist yet.")

    def _warn_if_response_has_no_expiry(self, response: Any, endpoint: str) -> None:

        if endpoint in self._expiry_warned:
            return

        if not getattr(response, "from_cache", False):
            return

        if getattr(response, "expires", "missing") is None:
            self._expiry_warned.add(endpoint)
            self.logger.warning(
                "Cached CoinGecko response for %s was stored without an expiry (created %s) "
                "and can be served indefinitely",
                endpoint,
                getattr(response, "created_at", None),
            )

    def _warn_if_source_data_is_stale(self, processed_global: dict[str, Any]) -> None:

        source_age = self._source_age_hours({"data": processed_global})
        if source_age is None or source_age <= self.SOURCE_STALE_AFTER_HOURS:
            return

        self.logger.warning(
            "CoinGecko global data is %.1f h old according to the API (updated_at %s)",
            source_age,
            processed_global.get("source_updated_at"),
        )

    def _source_age_hours(self, cached_data: dict[str, Any]) -> float | None:

        data = cached_data.get("data")
        source_ts = data.get("source_updated_at") if isinstance(data, dict) else None
        source_ts = source_ts or cached_data.get("timestamp")
        if not source_ts:
            return None

        try:
            source_time = datetime.fromisoformat(str(source_ts))
        except (TypeError, ValueError):
            return None

        if source_time.tzinfo is None:
            source_time = source_time.replace(tzinfo=timezone.utc)

        return (datetime.now(timezone.utc) - source_time).total_seconds() / 3600

    async def close(self) -> None:
        if self.session:
            try:
                await asyncio.wait_for(self.session.close(), timeout=1.0)
            except asyncio.TimeoutError:
                self.logger.error("CoinGecko session close timed out")
            except Exception as e:  # noqa: BLE001
                self.logger.error("Error closing CoinGecko session: %s", e)
            finally:
                self.session = None

