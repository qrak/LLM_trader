from __future__ import annotations

import asyncio
import copy
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.utils.timeframe_validator import TimeframeValidator


class MarketDataUnavailable(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class MarketDataSlot:
    exchange: str
    pair: str
    timeframe: str
    slot_ms: int

    @classmethod
    def for_time(
        cls,
        exchange: str,
        pair: str,
        timeframe: str,
        moment: datetime | None = None,
    ) -> MarketDataSlot:
        current = moment or datetime.now(UTC)
        if current.tzinfo is None:
            current = current.replace(tzinfo=UTC)
        timeframe_ms = TimeframeValidator.to_minutes(timeframe) * 60_000
        now_ms = int(current.timestamp() * 1000)
        slot_ms = TimeframeValidator.calculate_next_candle_time(now_ms, timeframe) - timeframe_ms
        return cls(exchange=exchange, pair=pair, timeframe=timeframe, slot_ms=slot_ms)


@dataclass(frozen=True, slots=True)
class MarketDataSnapshot:
    slot: MarketDataSlot
    ohlcv_candles: NDArray[np.float64]
    current_price: float
    timestamps: list[datetime]
    long_term_data: dict[str, Any] | None
    weekly_ohlcv: NDArray[np.float64] | None
    sentiment: dict[str, Any] | None
    market_overview: dict[str, Any]
    microstructure: dict[str, Any]
    coin_details: dict[str, Any]
    current_ticker: dict[str, Any] | None
    rag_context: str | None
    article_urls: dict[str, Any]
    rag_query: str | None

    def clone(self) -> MarketDataSnapshot:
        return MarketDataSnapshot(
            slot=self.slot,
            ohlcv_candles=self.ohlcv_candles.copy(),
            current_price=self.current_price,
            timestamps=list(self.timestamps),
            long_term_data=copy.deepcopy(self.long_term_data),
            weekly_ohlcv=None if self.weekly_ohlcv is None else self.weekly_ohlcv.copy(),
            sentiment=copy.deepcopy(self.sentiment),
            market_overview=copy.deepcopy(self.market_overview),
            microstructure=copy.deepcopy(self.microstructure),
            coin_details=copy.deepcopy(self.coin_details),
            current_ticker=copy.deepcopy(self.current_ticker),
            rag_context=self.rag_context,
            article_urls=copy.deepcopy(self.article_urls),
            rag_query=self.rag_query,
        )


@dataclass(slots=True)
class _MarketDataEntry:
    task: asyncio.Future[MarketDataSnapshot]
    completed_at: float | None = None


class MarketDataSnapshotCache:
    REUSE_TTL_SECONDS = 30.0

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._entries: dict[MarketDataSlot, _MarketDataEntry] = {}
        self._clock = clock

    async def get(
        self,
        slot: MarketDataSlot,
        loader: Callable[[], Awaitable[MarketDataSnapshot]],
    ) -> MarketDataSnapshot:
        self._prune_older_slots(slot)
        entry = self._entries.get(slot)
        if entry is not None and self._stale(entry):
            del self._entries[slot]
            entry = None
        if entry is None:
            entry = _MarketDataEntry(asyncio.ensure_future(loader()))
            self._entries[slot] = entry
            entry.task.add_done_callback(
                lambda done, key=slot, item=entry: self._finish(key, item, done)
            )
        snapshot = await asyncio.shield(entry.task)
        return snapshot.clone()

    def _stale(self, entry: _MarketDataEntry) -> bool:
        task = entry.task
        if not task.done():
            return False
        if task.cancelled():
            return True
        if task.exception() is not None:
            return True
        return (
            entry.completed_at is not None
            and self._clock() - entry.completed_at >= self.REUSE_TTL_SECONDS
        )

    def _finish(
        self,
        slot: MarketDataSlot,
        entry: _MarketDataEntry,
        task: asyncio.Future[MarketDataSnapshot],
    ) -> None:
        if not task.cancelled() and task.exception() is None:
            entry.completed_at = self._clock()
            return
        if self._entries.get(slot) is entry:
            del self._entries[slot]

    def _prune_older_slots(self, slot: MarketDataSlot) -> None:
        for key in list(self._entries):
            if (
                key.exchange == slot.exchange
                and key.pair == slot.pair
                and key.timeframe == slot.timeframe
                and key.slot_ms != slot.slot_ms
            ):
                del self._entries[key]
