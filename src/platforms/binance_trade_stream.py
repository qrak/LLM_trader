
from __future__ import annotations

import asyncio
import json
import math
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import aiohttp

from src.logger.logger import Logger

PRODUCTION_STREAM_BASE = "wss://stream.binance.com:9443/ws"
TESTNET_STREAM_BASE = "wss://stream.testnet.binance.vision/ws"
RECONNECT_MIN_SECONDS = 1.0
RECONNECT_MAX_SECONDS = 30.0
HEALTHY_CONNECTION_SECONDS = 60.0
FUTURE_SKEW_SECONDS = 5.0


@dataclass(frozen=True)
class MarketPrint:
    price: float
    timestamp_ms: int

    def age_seconds(self, now: datetime) -> float:

        traded_at = datetime.fromtimestamp(self.timestamp_ms / 1000.0, tz=UTC)
        return (now - traded_at).total_seconds()

    def is_fresh(self, now: datetime, max_age_seconds: float) -> bool:

        age = self.age_seconds(now)
        return -FUTURE_SKEW_SECONDS <= age <= max_age_seconds


class BinanceTradeStream:
    EXCHANGE_ID = "binance"

    def __init__(
        self,
        logger: Logger,
        symbol: str,
        *,
        sandbox: bool = False,
        on_print: Callable[[MarketPrint], Awaitable[None]] | None = None,
        session: aiohttp.ClientSession | None = None,
    ) -> None:
        self.logger = logger
        self.symbol = symbol
        self.sandbox = sandbox
        self.on_print = on_print
        self._session = session
        self._owns_session = session is None
        self._latest: MarketPrint | None = None
        self._task: asyncio.Task[None] | None = None
        self._stopping = False

    @staticmethod
    def stream_symbol(symbol: str) -> str:

        return symbol.replace("/", "").replace(":", "").lower()

    @staticmethod
    def stream_url(symbol: str, sandbox: bool) -> str:

        base = TESTNET_STREAM_BASE if sandbox else PRODUCTION_STREAM_BASE
        return f"{base}/{BinanceTradeStream.stream_symbol(symbol)}@trade"

    @staticmethod
    def parse_message(text: str) -> MarketPrint | None:

        try:
            payload: Any = json.loads(text)
        except (TypeError, ValueError):
            return None
        if not isinstance(payload, dict) or payload.get("e") != "trade":
            return None
        price = payload.get("p")
        stamp = payload.get("T")
        if isinstance(price, bool) or isinstance(stamp, bool):
            return None
        if not isinstance(price, (int, float, str)) or not isinstance(stamp, (int, float)):
            return None
        try:
            price_value = float(price)
            stamp_value = int(stamp)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(price_value) or price_value <= 0 or stamp_value <= 0:
            return None
        return MarketPrint(price=price_value, timestamp_ms=stamp_value)

    async def start(self) -> None:

        if self._task is not None and not self._task.done():
            return
        self._stopping = False
        self._task = asyncio.create_task(self._run(), name="Binance-Trade-Stream")

    async def stop(self) -> None:

        self._stopping = True
        task = self._task
        self._task = None
        if task is not None and not task.done():
            task.cancel()
            try:
                await asyncio.wait_for(task, timeout=5.0)
            except TimeoutError:
                self.logger.warning("Binance trade stream did not stop within 5 s; abandoning it")
            except asyncio.CancelledError:
                pass
        if self._owns_session and self._session is not None and not self._session.closed:
            await self._session.close()
            self._session = None

    def latest(self) -> MarketPrint | None:

        return self._latest

    async def _client(self) -> aiohttp.ClientSession:

        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession()
        return self._session

    async def _run(self) -> None:

        delay = RECONNECT_MIN_SECONDS
        while not self._stopping:
            connected_at = time.monotonic()
            try:
                await self._consume()
            except asyncio.CancelledError:
                raise
            except Exception as error:  # noqa: BLE001
                self.logger.warning("Binance trade stream interrupted: %s", error)
            if self._stopping:
                return
            if time.monotonic() - connected_at >= HEALTHY_CONNECTION_SECONDS:
                delay = RECONNECT_MIN_SECONDS
            await asyncio.sleep(delay)
            delay = min(delay * 2, RECONNECT_MAX_SECONDS)

    async def _consume(self) -> None:

        session = await self._client()
        url = self.stream_url(self.symbol, self.sandbox)
        async with session.ws_connect(url, heartbeat=20.0) as socket:
            self.logger.info("Binance trade stream connected: %s", url)
            async for message in socket:
                if message.type == aiohttp.WSMsgType.TEXT:
                    await self._handle_text(message.data)
                    continue
                if message.type in (
                    aiohttp.WSMsgType.CLOSED,
                    aiohttp.WSMsgType.CLOSE,
                    aiohttp.WSMsgType.ERROR,
                ):
                    return

    async def _handle_text(self, text: str) -> None:

        print_ = self.parse_message(text)
        if print_ is None:
            return
        self._latest = print_
        handler = self.on_print
        if handler is None:
            return
        try:
            await handler(print_)
        except Exception:
            self.logger.exception("Binance trade stream price handler failed")
