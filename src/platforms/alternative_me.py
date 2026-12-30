
import asyncio
import json
import os
from datetime import UTC, datetime, timedelta
from typing import Any

import aiohttp

from src.logger.logger import Logger
from src.utils.decorators import retry_async


class AlternativeMeAPI:
    FEAR_GREED_INDEX_URL = "https://api.alternative.me/fng/"
    FEAR_GREED_HISTORY_URL = "https://api.alternative.me/fng/?limit={limit}&format=json"

    def __init__(
        self,
        logger: Logger,
        *,
        data_dir: str,
        cache_update_hours: float,
        base_url: str,
    ) -> None:
        self.logger = logger
        self.data_dir = data_dir
        self.FEAR_GREED_INDEX_URL = f"{base_url.rstrip('/')}/fng/"
        self.FEAR_GREED_HISTORY_URL = f"{base_url.rstrip('/')}/fng/?limit={{limit}}&format=json"
        self.update_interval = timedelta(hours=cache_update_hours)
        self.fear_greed_cache_file = os.path.join(data_dir, "fear_greed_index.json")
        self.fear_greed_history_file = os.path.join(data_dir, "fear_greed_history.json")
        self.last_update: datetime | None = None
        self.current_index: dict[str, Any] | None = None
        self.history: list[dict[str, Any]] = []
        self.history_update: datetime | None = None
        self.history_limit = 0
        self.session: aiohttp.ClientSession | None = None

        os.makedirs(data_dir, exist_ok=True)

    async def initialize(self) -> None:

        self.session = aiohttp.ClientSession()

        if await asyncio.to_thread(os.path.exists, self.fear_greed_cache_file):
            try:
                cached_data = await asyncio.to_thread(self._read_cache_file, self.fear_greed_cache_file)
                if "timestamp" in cached_data and "data" in cached_data:
                    loaded_time = datetime.fromisoformat(cached_data["timestamp"])
                    if loaded_time.tzinfo is None:
                        loaded_time = loaded_time.replace(tzinfo=UTC)
                    self.last_update = loaded_time
                    self.current_index = cached_data["data"]
                    self.logger.debug("Loaded Fear & Greed cache from %s", self.last_update.isoformat())
            except Exception as e:  # noqa: BLE001
                self.logger.error("Error loading Fear & Greed cache: %s", e)

        if await asyncio.to_thread(os.path.exists, self.fear_greed_history_file):
            try:
                cached_history = await asyncio.to_thread(
                    self._read_cache_file, self.fear_greed_history_file
                )
                if "timestamp" in cached_history and "data" in cached_history:
                    loaded_time = datetime.fromisoformat(cached_history["timestamp"])
                    if loaded_time.tzinfo is None:
                        loaded_time = loaded_time.replace(tzinfo=UTC)
                    self.history_update = loaded_time
                    self.history = list(cached_history["data"])
                    self.history_limit = int(cached_history.get("limit", len(self.history)))
                    self.logger.debug(
                        "Loaded %s Fear & Greed history rows from cache", len(self.history)
                    )
            except Exception as e:  # noqa: BLE001
                self.logger.error("Error loading Fear & Greed history cache: %s", e)

    def _read_cache_file(self, path: str) -> dict[str, Any]:

        with open(path, encoding="utf-8") as f:
            return json.load(f)

    def _write_cache_file(self, path: str, data: dict[str, Any]) -> None:

        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    @retry_async(max_retries=3, initial_delay=2, backoff_factor=2, max_delay=30)
    async def get_fear_greed_index(self, force_refresh: bool = False) -> dict[str, Any]:

        current_time = datetime.now(UTC)

        if not force_refresh and self.last_update and self.current_index and \
           current_time - self.last_update < self.update_interval and \
           self._published_today(self.current_index.get("timestamp", 0)):
            self.logger.debug("Using cached Fear & Greed data from %s", self.last_update.isoformat())
            return self.current_index

        self.logger.debug("Fetching fresh Fear & Greed Index data")

        if self.session is None or self.session.closed:
            self.session = aiohttp.ClientSession()

        client_timeout = aiohttp.ClientTimeout(total=30)
        async with self.session.get(self.FEAR_GREED_INDEX_URL, timeout=client_timeout) as resp:
            if resp.status == 200:
                data = await resp.json()
                if data and "data" in data and len(data["data"]) > 0:
                    index_data = data["data"][0]

                    result = {
                        "value": int(index_data.get("value", 0)),
                        "value_classification": index_data.get("value_classification", "Unknown"),
                        "timestamp": int(index_data.get("timestamp", 0)),
                        "time": datetime.fromtimestamp(int(index_data.get("timestamp", 0)), tz=UTC).isoformat()
                    }

                    cache_data = {
                        "timestamp": current_time.isoformat(),
                        "data": result
                    }

                    await asyncio.to_thread(
                        self._write_cache_file, self.fear_greed_cache_file, cache_data
                    )

                    self.last_update = current_time
                    self.current_index = result
                    self.logger.debug("Updated Fear & Greed cache with value: %s - %s", result["value"], result["value_classification"])

                    return result

                self.logger.warning("Invalid Fear & Greed Index API response format")
            else:
                self.logger.error("Fear & Greed API request failed with status %s", resp.status)

        if self.current_index:
            self.logger.warning("Using cached Fear & Greed data as fallback after API failure")
            return self.current_index

        return {
            "value": 0,
            "value_classification": "Unknown",
            "timestamp": 0,
            "time": current_time.isoformat()
        }

    @retry_async(max_retries=3, initial_delay=2, backoff_factor=2, max_delay=30)
    async def get_historical_fear_greed(self, days: int = 30) -> list[dict[str, Any]]:

        limit = min(max(days, 1), 365)
        if self._history_is_fresh(limit):
            self.logger.debug("Using cached Fear & Greed history from %s", self.history_update)
            return [dict(item) for item in self.history[:limit]]
        url = self.FEAR_GREED_HISTORY_URL.format(limit=limit)

        if self.session is None or self.session.closed:
            self.session = aiohttp.ClientSession()

        client_timeout = aiohttp.ClientTimeout(total=45)
        async with self.session.get(url, timeout=client_timeout) as resp:
            if resp.status == 200:
                data = await resp.json()
                if data and "data" in data:
                    history = []
                    for item in data["data"]:
                        history.append({
                            "value": int(item.get("value", 0)),
                            "value_classification": item.get("value_classification", "Unknown"),
                            "timestamp": int(item.get("timestamp", 0)),
                            "time": datetime.fromtimestamp(int(item.get("timestamp", 0)), tz=UTC).isoformat()
                        })

                    history.sort(key=lambda x: x["timestamp"], reverse=True)
                    await self._store_history(history, limit)
                    return [dict(item) for item in history[:limit]]

                self.logger.warning("Invalid Fear & Greed History API response format")
            else:
                self.logger.error("Fear & Greed History API request failed with status %s", resp.status)

        if self.history:
            self.logger.warning("Using cached Fear & Greed history as fallback after API failure")
            return [dict(item) for item in self.history[:limit]]
        return []

    def _history_is_fresh(self, limit: int) -> bool:

        if not self.history or self.history_update is None or self.history_limit < limit:
            return False
        return datetime.now(UTC) - self.history_update < self.update_interval and \
            self._published_today(self.history[0]["timestamp"])

    @staticmethod
    def _published_today(timestamp: int) -> bool:

        return datetime.fromtimestamp(int(timestamp), tz=UTC).date() == datetime.now(UTC).date()

    async def _store_history(self, history: list[dict[str, Any]], limit: int) -> None:

        self.history = history[:limit]
        self.history_limit = limit
        self.history_update = datetime.now(UTC)
        payload = {
            "timestamp": self.history_update.isoformat(),
            "limit": limit,
            "data": self.history,
        }
        await asyncio.to_thread(
            self._write_cache_file, self.fear_greed_history_file, payload
        )

    async def close(self) -> None:

        if self.session and not self.session.closed:
            await self.session.close()

