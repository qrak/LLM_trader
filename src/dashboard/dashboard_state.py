
import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from src.dashboard.routers.ws_router import ConnectionManager

if TYPE_CHECKING:
    from src.dashboard.publisher import DashboardPublisher

PRICE_CHART_CACHE_PREFIX = "price_chart:"


@dataclass
class DashboardState:
    # pylint: disable=too-many-instance-attributes
    next_check_utc: datetime | None = None
    current_price: float | None = None
    brain_rebuild_status: str = "idle"
    brain_rebuild_started_at: datetime | None = None
    brain_rebuild_completed_at: datetime | None = None
    brain_rebuild_message: str = ""
    brain_rebuild_sequence: int = 0
    lifecycle_provider: Callable[[], dict[str, Any]] | None = field(default=None, repr=False)
    venue_stop_provider: Callable[[dict[str, Any]], float | None] | None = field(default=None, repr=False)
    publisher: "DashboardPublisher | None" = field(default=None, repr=False)
    _cache: dict[str, Any] = field(default_factory=dict)
    cache_timestamps: dict[str, float] = field(default_factory=dict)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)
    connection_manager: ConnectionManager | None = field(default=None, repr=False)
    account_peers: list["DashboardState"] = field(default_factory=list, repr=False)

    async def update_price(self, price: float) -> None:

        async with self._lock:
            self.current_price = price

    async def broadcast_price(self, price: float, at: str) -> None:

        await self.broadcast({
            "type": "price",
            "data": {"current_price": price, "at": at},
        })

    async def publish_cycle(self) -> None:

        if self.publisher is None:
            return
        await self.publisher.cycle()

    async def publish_trade_closed(self) -> None:

        if self.publisher is None:
            return
        await self.publisher.trade_closed()
        for peer in self.account_peers:
            await peer.publish_account_trade_closed()

    async def publish_account_trade_closed(self) -> None:

        if self.publisher is None:
            return
        await self.publisher.account_trade_closed()

    async def publish_brain_updated(self) -> None:

        if self.publisher is None:
            return
        await self.publisher.brain_updated()

    async def publish_news(self) -> None:

        if self.publisher is None:
            return
        await self.publisher.news_refreshed()

    async def update_next_check(self, next_time: datetime) -> None:

        async with self._lock:
            self.next_check_utc = next_time
        self.invalidate_cache_prefix(PRICE_CHART_CACHE_PREFIX)
        await self.broadcast({"type": "countdown", "next_check_utc": next_time.isoformat()})

    async def broadcast(self, data: dict[str, Any]) -> None:

        if self.connection_manager:
            await self.connection_manager.broadcast(data)

    def get_countdown_data(self) -> dict[str, Any]:

        if not self.next_check_utc:
            return {"next_check_utc": None, "seconds_remaining": None}
        now = datetime.now(timezone.utc)
        next_check = (
            self.next_check_utc.replace(tzinfo=timezone.utc)
            if self.next_check_utc.tzinfo is None
            else self.next_check_utc
        )
        remaining = (next_check - now).total_seconds()
        return {
            "next_check_utc": self.next_check_utc.isoformat(),
            "seconds_remaining": max(0, int(remaining))
        }

    def get_cached(self, key: str, ttl_seconds: float = 30.0) -> Any | None:

        cached_time = self.cache_timestamps.get(key, 0)
        if time.time() - cached_time > ttl_seconds:
            return None
        return self._cache.get(key)

    def set_cached(self, key: str, value: Any) -> None:

        if len(self._cache) >= 100 and key not in self._cache:  # noqa: SIM102
            if self.cache_timestamps:
                oldest_key = min(self.cache_timestamps, key=lambda cache_key: self.cache_timestamps[cache_key])
                self.invalidate_cache(oldest_key)
        self._cache[key] = value
        self.cache_timestamps[key] = time.time()

    def invalidate_cache(self, key: str) -> None:

        self._cache.pop(key, None)
        self.cache_timestamps.pop(key, None)

    def invalidate_cache_prefix(self, prefix: str) -> None:

        for key in list(self._cache):
            if key.startswith(prefix):
                self.invalidate_cache(key)

    def invalidate_brain_caches(self) -> None:

        for key in ("brain_status", "position", "rules", "performance_history", "statistics", "decision_summary"):
            self.invalidate_cache(key)
        for prefix in ("vectors_", "decision_summary"):
            self.invalidate_cache_prefix(prefix)

    def get_brain_lifecycle(self) -> dict[str, Any]:

        return {
            "status": self.brain_rebuild_status,
            "started_at": self.brain_rebuild_started_at.isoformat() if self.brain_rebuild_started_at else None,
            "completed_at": self.brain_rebuild_completed_at.isoformat() if self.brain_rebuild_completed_at else None,
            "message": self.brain_rebuild_message,
            "sequence": self.brain_rebuild_sequence,
        }

    def get_lifecycle_state(self) -> dict[str, Any]:

        provider = self.lifecycle_provider
        if provider is None:
            return {"available": False}
        try:
            snapshot = provider()
        except Exception as exc:  # noqa: BLE001
            return {"available": False, "error": type(exc).__name__}
        if not isinstance(snapshot, dict):
            return {"available": False}
        return {"available": True, **snapshot}

    async def mark_brain_rebuild_started(self, message: str = "Brain learning from closed trade") -> None:

        async with self._lock:
            self.brain_rebuild_sequence += 1
            self.brain_rebuild_status = "updating"
            self.brain_rebuild_started_at = datetime.now(timezone.utc)
            self.brain_rebuild_completed_at = None
            self.brain_rebuild_message = message
            lifecycle = self.get_brain_lifecycle()
        self.invalidate_brain_caches()
        await self.broadcast({"type": "brain_rebuild_started", "data": lifecycle})

    async def mark_brain_rebuild_completed(self, message: str = "Brain state rebuilt") -> None:

        async with self._lock:
            self.brain_rebuild_status = "rebuilt"
            self.brain_rebuild_completed_at = datetime.now(timezone.utc)
            self.brain_rebuild_message = message
            lifecycle = self.get_brain_lifecycle()
        self.invalidate_brain_caches()
        await self.broadcast({"type": "brain_rebuild_completed", "data": lifecycle})
        await self.publish_brain_updated()

    async def mark_brain_rebuild_failed(self, message: str) -> None:

        async with self._lock:
            self.brain_rebuild_status = "error"
            self.brain_rebuild_completed_at = datetime.now(timezone.utc)
            self.brain_rebuild_message = message
            lifecycle = self.get_brain_lifecycle()
        self.invalidate_brain_caches()
        await self.broadcast({"type": "brain_rebuild_failed", "data": lifecycle})
        await self.publish_brain_updated()

