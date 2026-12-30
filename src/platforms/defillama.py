
import asyncio
import json
import os
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any, ClassVar, cast

import aiohttp
from pydantic import BaseModel, Field

from src.logger.logger import Logger
from src.utils.data_utils import atomic_write_json


class StablecoinData(BaseModel):
    id: str = Field(default="")
    name: str = Field(default="")
    symbol: str = Field(default="")
    gecko_id: str | None = None
    pegType: str | None = None
    circulating: float = Field(default=0.0)
    circulatingPrevDay: float = Field(default=0.0)
    circulatingPrev1Week: float = Field(default=0.0)
    circulatingPrev1Month: float = Field(default=0.0)

    @property
    def price(self) -> float:
        return 1.0

class ChainTVLData(BaseModel):
    gecko_id: str | None = None
    tvl: float = Field(default=0.0)
    tokenSymbol: str | None = None
    cmcId: str | int | None = None
    name: str = Field(default="Unknown")
    chainId: str | int | None = None

class DexVolumeData(BaseModel):
    total_24h: float = Field(default=0.0)
    change_1d: float = Field(default=0.0)
    top_protocols: list[dict[str, Any]] = Field(default_factory=list)

class FeesData(BaseModel):
    total_24h_fees: float = Field(default=0.0)
    total_24h_revenue: float = Field(default=0.0)
    top_earners: list[dict[str, Any]] = Field(default_factory=list)

class OptionsData(BaseModel):
    notional_volume_24h: float = Field(default=0.0)
    premium_volume_24h: float = Field(default=0.0)
    top_protocols: list[dict[str, Any]] = Field(default_factory=list)

class DeFiFundamentalsData(BaseModel):
    macro: "MacroMarketData"
    dex_volumes: DexVolumeData | None = None
    fees: FeesData | None = None
    options: OptionsData | None = None
    component_age_seconds: dict[str, float] = Field(default_factory=dict)
    stale_components: list[str] = Field(default_factory=list)


class MacroMarketData(BaseModel):
    stablecoins_market_cap: float
    stablecoins_24h_change: float
    total_tvl: float
    top_chains: list[ChainTVLData]


class DefiLlamaClient:
    DEFILLAMA_CACHE_FILE = "defillama_fundamentals.json"
    COMPONENT_NAMES = ("macro", "dex_volumes", "fees", "options")
    _COMPONENT_TYPES: ClassVar[dict[str, type[BaseModel]]] = {
        "macro": MacroMarketData,
        "dex_volumes": DexVolumeData,
        "fees": FeesData,
        "options": OptionsData,
    }

    def __init__(self, logger: Logger, session: aiohttp.ClientSession | None = None, *,
                 cache_dir: str, update_interval_hours: float,
                 fetch_timeout_seconds: float, max_stale_hours: float,
                 base_url: str, stablecoins_url: str,
                 clock: Callable[[], datetime] | None = None):
        if fetch_timeout_seconds <= 0 or max_stale_hours <= 0 or update_interval_hours <= 0:
            raise ValueError("DefiLlama intervals and timeout must be positive")
        self.logger = logger
        self._external_session = session is not None
        self.session = session

        self.base_url = base_url.rstrip("/")
        self.stablecoins_url = stablecoins_url.rstrip("/")
        self.cache_dir = cache_dir
        self.update_interval = timedelta(hours=update_interval_hours)
        self.fetch_timeout_seconds = fetch_timeout_seconds
        self.max_stale = timedelta(hours=max_stale_hours)
        self._clock = clock or (lambda: datetime.now(UTC))
        self.cache_file_path = f"{cache_dir}/{self.DEFILLAMA_CACHE_FILE}"
        self.last_update: datetime | None = None
        self._refresh_task: asyncio.Task[DeFiFundamentalsData | None] | None = None

        os.makedirs(self.cache_dir, exist_ok=True)

        self._load_cache_metadata()

    @staticmethod
    def _utc(value: datetime) -> datetime:
        return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)

    def _load_cache_metadata(self):

        try:
            if os.path.exists(self.cache_file_path):
                with open(self.cache_file_path, encoding="utf-8") as f:
                    data = json.load(f)
                    if "timestamp" in data:
                        self.last_update = self._utc(datetime.fromisoformat(data["timestamp"]))
        except Exception as e:  # noqa: BLE001
            self.logger.debug("Could not read DefiLlama cache metadata: %s", e)

    def _read_cache_file_sync(self) -> dict[str, Any]:

        if not os.path.exists(self.cache_file_path):
            return {}
        with open(self.cache_file_path, encoding="utf-8") as f:
            return json.load(f)

    def _write_cache_file_sync(self, cache_payload: dict[str, Any]) -> None:

        atomic_write_json(self.cache_file_path, cache_payload, ensure_ascii=False)

    async def _get_session(self) -> aiohttp.ClientSession:
        if self.session is None:
            self.session = aiohttp.ClientSession()
        return self.session

    async def _fetch_json(self, url: str, expected_type: type) -> Any | None:

        try:
            session = await self._get_session()
            async with session.get(url) as response:
                if response.status != 200:
                    self.logger.warning("DefiLlama %s answered HTTP %s", url, response.status)
                    return None
                body = await response.read()
        except Exception as e:  # noqa: BLE001
            self.logger.error("DefiLlama request to %s failed: %s", url, e)
            return None

        try:
            data = json.loads(body)
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            preview = body[:160].decode("utf-8", "replace").replace("\n", " ")
            self.logger.error("DefiLlama %s did not return JSON (%s): %s", url, e, preview)
            return None

        if not isinstance(data, expected_type):
            self.logger.error(
                "DefiLlama %s returned %s, expected %s",
                url, type(data).__name__, expected_type.__name__,
            )
            return None
        return data

    @staticmethod
    def _records(value: Any) -> list[dict[str, Any]]:

        if not isinstance(value, list):
            return []
        return [item for item in value if isinstance(item, dict)]

    async def get_stablecoins(self) -> list[StablecoinData]:

        data = await self._fetch_json(f"{self.stablecoins_url}/stablecoins", dict)
        if data is None:
            return []
        pegged = data.get("peggedAssets")
        if not isinstance(pegged, list):
            self.logger.error("DefiLlama stablecoins payload has no peggedAssets list")
            return []
        return [
            StablecoinData(
                id=item.get("id", ""),
                name=item.get("name", ""),
                symbol=item.get("symbol", ""),
                gecko_id=item.get("gecko_id"),
                pegType=item.get("pegType"),
                circulating=float(item.get("circulating", {}).get("peggedUSD", 0) or 0),
                circulatingPrevDay=float(item.get("circulatingPrevDay", {}).get("peggedUSD", 0) or 0),
                circulatingPrev1Week=float(item.get("circulatingPrev1Week", {}).get("peggedUSD", 0) or 0),
                circulatingPrev1Month=float(item.get("circulatingPrev1Month", {}).get("peggedUSD", 0) or 0)
            )
            for item in self._records(pegged)
            if item.get("circulating", {}).get("peggedUSD") is not None
        ]

    async def get_chains_tvl(self) -> list[ChainTVLData]:

        data = await self._fetch_json(f"{self.base_url}/v2/chains", list)
        if data is None:
            return []
        return [ChainTVLData(**item) for item in self._records(data)]

    async def get_macro_overview(self) -> MacroMarketData | None:

        try:
            stables, chains = await asyncio.gather(
                self.get_stablecoins(),
                self.get_chains_tvl()
            )

            if not stables or not chains:
                self.logger.warning(
                    "Macro overview unavailable: stablecoins=%s chains=%s",
                    len(stables), len(chains)
                )
                return None

            total_stable_mc = sum(s.circulating for s in stables)
            total_stable_mc_prev = sum(s.circulatingPrevDay for s in stables)
            stable_change = (
                (total_stable_mc - total_stable_mc_prev) / total_stable_mc_prev * 100
                if total_stable_mc_prev else 0
            )

            total_tvl = sum(c.tvl for c in chains)

            top_chains = sorted(chains, key=lambda x: x.tvl, reverse=True)[:5]

            return MacroMarketData(
                stablecoins_market_cap=total_stable_mc,
                stablecoins_24h_change=stable_change,
                total_tvl=total_tvl,
                top_chains=top_chains
            )
        except Exception as e:  # noqa: BLE001
            self.logger.error("Error building macro overview: %s", e)
            return None

    async def close(self):

        task = self._refresh_task
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        self._refresh_task = None
        if not self._external_session and self.session:
            await self.session.close()
            self.session = None

    def _safe_float(self, value: Any) -> float:

        try:
            if value is None:
                return 0.0
            return float(value)
        except (ValueError, TypeError):
            return 0.0

    async def get_dex_volumes(self) -> DexVolumeData | None:

        data = await self._fetch_json(f"{self.base_url}/overview/dexs", dict)
        if data is None:
            return None
        protocols = self._records(data.get("protocols"))
        top_protocols = sorted(
            [p for p in protocols if self._safe_float(p.get("total24h")) > 0],
            key=lambda x: self._safe_float(x.get("total24h")),
            reverse=True
        )[:5]

        return DexVolumeData(
            total_24h=self._safe_float(data.get("total24h")),
            change_1d=self._safe_float(data.get("change_1d")),
            top_protocols=top_protocols
        )

    async def get_fees_data(self) -> FeesData | None:

        data = await self._fetch_json(f"{self.base_url}/overview/fees", dict)
        if data is None:
            return None
        protocols = self._records(data.get("protocols"))
        top_earners = sorted(
            [p for p in protocols if self._safe_float(p.get("total24h")) > 0],
            key=lambda x: self._safe_float(x.get("total24h")),
            reverse=True
        )[:5]

        total_revenue = sum(
            self._safe_float(p.get("total24hRevenue")) for p in protocols
        ) if protocols else 0

        return FeesData(
            total_24h_fees=self._safe_float(data.get("total24h")),
            total_24h_revenue=total_revenue,
            top_earners=top_earners
        )

    async def get_options_data(self) -> OptionsData | None:

        data = await self._fetch_json(f"{self.base_url}/overview/options", dict)
        if data is None:
            return None
        protocols = self._records(data.get("protocols"))
        top_protocols = sorted(
            [p for p in protocols if self._safe_float(p.get("totalNotionalVolume")) > 0],
            key=lambda x: self._safe_float(x.get("totalNotionalVolume")),
            reverse=True
        )[:5]

        return OptionsData(
            notional_volume_24h=self._safe_float(data.get("totalNotionalVolume")),
            premium_volume_24h=self._safe_float(data.get("totalPremiumVolume")),
            top_protocols=top_protocols
        )

    def _components_from_cache(self, payload: dict[str, Any]) -> dict[str, tuple[BaseModel, datetime]]:
        components: dict[str, tuple[BaseModel, datetime]] = {}
        raw_components = payload.get("components") if isinstance(payload, dict) else None
        if isinstance(raw_components, dict):
            for name in self.COMPONENT_NAMES:
                entry = raw_components.get(name)
                if not isinstance(entry, dict):
                    continue
                try:
                    fetched_at = self._utc(datetime.fromisoformat(entry["fetched_at"]))
                    model = self._COMPONENT_TYPES[name](**entry["data"])
                except (KeyError, TypeError, ValueError) as e:
                    self.logger.warning("Ignoring invalid cached DefiLlama %s: %s", name, e)
                    continue
                components[name] = (model, fetched_at)
            return components
        timestamp = payload.get("timestamp") if isinstance(payload, dict) else None
        raw_data = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(timestamp, str) or not isinstance(raw_data, dict):
            return components
        try:
            fetched_at = self._utc(datetime.fromisoformat(timestamp))
        except ValueError:
            return components
        for name in self.COMPONENT_NAMES:
            value = raw_data.get(name)
            if not isinstance(value, dict):
                continue
            try:
                model = self._COMPONENT_TYPES[name](**value)
            except (TypeError, ValueError) as e:
                self.logger.warning("Ignoring invalid cached DefiLlama %s: %s", name, e)
                continue
            components[name] = (model, fetched_at)
        return components

    async def _read_components_from_cache(self) -> dict[str, tuple[BaseModel, datetime]]:
        try:
            payload = await asyncio.to_thread(self._read_cache_file_sync)
        except Exception as e:  # noqa: BLE001
            self.logger.warning("Failed to read DefiLlama cache: %s", e)
            return {}
        return self._components_from_cache(payload)

    def _build_snapshot(self, components: dict[str, tuple[BaseModel, datetime]],
                        now: datetime) -> DeFiFundamentalsData | None:
        values: dict[str, BaseModel] = {}
        ages: dict[str, float] = {}
        stale: list[str] = []
        for name in self.COMPONENT_NAMES:
            entry = components.get(name)
            if entry is None:
                continue
            model, fetched_at = entry
            age = max(0.0, (now - fetched_at).total_seconds())
            if age > self.max_stale.total_seconds():
                continue
            values[name] = model
            ages[name] = round(age, 3)
            if age > self.update_interval.total_seconds():
                stale.append(name)
        if "macro" not in values:
            return None
        return DeFiFundamentalsData(
            macro=cast(MacroMarketData, values["macro"]),
            dex_volumes=cast(DexVolumeData | None, values.get("dex_volumes")),
            fees=cast(FeesData | None, values.get("fees")),
            options=cast(OptionsData | None, values.get("options")),
            component_age_seconds=ages,
            stale_components=stale,
        )

    async def _fresh_cached_fundamentals(self, now: datetime) -> DeFiFundamentalsData | None:
        if self.last_update is None:
            return None
        elapsed = (now - self.last_update).total_seconds()
        if elapsed < 0 or elapsed >= self.update_interval.total_seconds():
            return None
        components = await self._read_components_from_cache()
        snapshot = self._build_snapshot(components, now)
        if snapshot is not None:
            self.logger.debug("Using cached DefiLlama data from %s", self.last_update.isoformat())
        return snapshot

    async def _refresh_fundamentals(self, now: datetime) -> DeFiFundamentalsData | None:
        previous = await self._read_components_from_cache()
        fetchers = (
            ("macro", self.get_macro_overview()),
            ("dex_volumes", self.get_dex_volumes()),
            ("fees", self.get_fees_data()),
            ("options", self.get_options_data()),
        )
        results = await asyncio.gather(
            *(asyncio.wait_for(coro, timeout=self.fetch_timeout_seconds) for _, coro in fetchers),
            return_exceptions=True,
        )
        components: dict[str, tuple[BaseModel, datetime]] = {}
        for (name, _), result in zip(fetchers, results, strict=True):
            if isinstance(result, BaseException):
                reason = f"timed out after {self.fetch_timeout_seconds}s" if isinstance(result, TimeoutError) else str(result)
                self.logger.warning("DefiLlama %s refresh failed: %s", name, reason)
            elif result is None:
                self.logger.warning("DefiLlama %s unavailable", name)
            else:
                components[name] = (result, now)
                continue
            cached = previous.get(name)
            if cached is None:
                continue
            age = (now - cached[1]).total_seconds()
            if age <= self.max_stale.total_seconds():
                components[name] = cached
                self.logger.warning(
                    "Using cached DefiLlama %s from %s (age %.0fs)",
                    name, cached[1].isoformat(), max(0.0, age),
                )
            else:
                self.logger.warning(
                    "Discarding DefiLlama %s cache older than %.0fs (age %.0fs)",
                    name, self.max_stale.total_seconds(), max(0.0, age),
                )

        fundamentals = self._build_snapshot(components, now)
        if fundamentals is None:
            self.logger.error("Macro data unavailable within max age, so DeFi fundamentals are skipped")
            return None

        cache_components = {}
        for name in self.COMPONENT_NAMES:
            model = getattr(fundamentals, name)
            entry = components.get(name)
            if model is not None and entry is not None:
                cache_components[name] = {
                    "fetched_at": entry[1].isoformat(),
                    "data": entry[0].model_dump(),
                }
        cache_payload = {
            "timestamp": now.isoformat(),
            "data": fundamentals.model_dump(),
            "components": cache_components,
        }
        try:
            await asyncio.to_thread(self._write_cache_file_sync, cache_payload)
            self.last_update = now
            if fundamentals.stale_components:
                self.logger.warning(
                    "Updated DefiLlama cache with stale components: %s",
                    ", ".join(fundamentals.stale_components),
                )
            else:
                self.logger.debug("Updated DefiLlama cache")
        except Exception as e:  # noqa: BLE001
            self.logger.warning("Failed to save DefiLlama cache: %s", e)
        return fundamentals

    async def _run_refresh(self, now: datetime) -> DeFiFundamentalsData | None:
        try:
            return await self._refresh_fundamentals(now)
        except Exception as e:  # noqa: BLE001
            self.logger.error("Error building DeFi fundamentals: %s", e)
            return None

    async def get_defi_fundamentals(self) -> DeFiFundamentalsData | None:
        now = self._utc(self._clock())
        task = self._refresh_task
        if task is None or task.done():
            cached = await self._fresh_cached_fundamentals(now)
            if cached is not None:
                return cached
            task = self._refresh_task
            if task is None or task.done():
                self.logger.debug("Fetching fresh DefiLlama fundamentals...")
                task = asyncio.create_task(self._run_refresh(now))
                self._refresh_task = task
        try:
            return await asyncio.shield(task)
        finally:
            if task.done() and self._refresh_task is task:
                self._refresh_task = None
