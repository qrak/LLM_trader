
from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .dashboard_state import DashboardState


@dataclass(frozen=True)
class DashboardProviders:
    status: Callable[[], Awaitable[dict[str, Any]]]
    position: Callable[[], Awaitable[dict[str, Any]]]
    costs: Callable[[], Awaitable[dict[str, Any]]]
    stats: Callable[[], Awaitable[dict[str, Any]]]
    decision: Callable[[], Awaitable[dict[str, Any]]]
    rules: Callable[[], Awaitable[list[dict[str, Any]]]]


class DashboardPublisher:
    PRICE_CACHE_PREFIX = "price_chart:"

    def __init__(
        self,
        state: DashboardState,
        providers: DashboardProviders,
        logger: logging.Logger,
    ) -> None:
        self._state = state
        self._providers = providers
        self._logger = logger

    async def snapshot(self) -> dict[str, Any]:
        snapshot: dict[str, Any] = {}
        for key, provider in self._snapshot_providers():
            payload = await self._build(key, provider)
            if payload is not None:
                snapshot[key] = payload
        snapshot["countdown"] = self._state.get_countdown_data()
        return snapshot

    async def cycle(self) -> None:
        self._state.invalidate_cache("costs")
        self._state.invalidate_brain_caches()
        self._state.invalidate_cache_prefix(self.PRICE_CACHE_PREFIX)
        await self._publish("status", self._providers.status)
        await self._publish("position", self._providers.position)
        await self._publish("costs", self._providers.costs)
        await self._publish("decision", self._providers.decision)
        await self._publish("rules", self._providers.rules)
        await self._invalidate("price", "last_prompt", "last_response")

    async def trade_closed(self) -> None:
        self._state.invalidate_cache("costs")
        self._state.invalidate_brain_caches()
        await self._publish("position", self._providers.position)
        await self._publish("stats", self._providers.stats)
        await self._publish("costs", self._providers.costs)
        await self._invalidate("history", "vectors", "post_mortems")

    async def account_trade_closed(self) -> None:
        self._state.invalidate_cache("costs")
        self._state.invalidate_brain_caches()
        await self._publish("stats", self._providers.stats)
        await self._publish("costs", self._providers.costs)
        await self._invalidate("history")

    async def brain_updated(self) -> None:
        self._state.invalidate_brain_caches()
        await self._publish("status", self._providers.status)
        await self._publish("rules", self._providers.rules)
        await self._invalidate("vectors", "post_mortems")

    async def news_refreshed(self) -> None:
        self._state.invalidate_cache("news")
        await self._invalidate("news")

    def _snapshot_providers(self) -> tuple[tuple[str, Callable[[], Awaitable[Any]]], ...]:
        return (
            ("status", self._providers.status),
            ("position", self._providers.position),
            ("costs", self._providers.costs),
            ("stats", self._providers.stats),
            ("decision", self._providers.decision),
            ("rules", self._providers.rules),
        )

    async def _build(
        self,
        kind: str,
        provider: Callable[[], Awaitable[Any]],
    ) -> Any | None:
        try:
            return await provider()
        except Exception:
            self._logger.exception("Dashboard payload %s is unavailable", kind)
            return None

    async def _publish(self, kind: str, provider: Callable[[], Awaitable[Any]]) -> None:
        payload = await self._build(kind, provider)
        if payload is None:
            return
        await self._state.broadcast({"type": kind, "data": payload})

    async def _invalidate(self, *channels: str) -> None:
        await self._state.broadcast({"type": "invalidate", "channels": list(channels)})
