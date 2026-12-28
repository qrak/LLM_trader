from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class MarketLogIdentity:
    market_id: str
    label: str


class MarketLogContext:
    _current: ContextVar[MarketLogIdentity | None] = ContextVar(
        "llm_trader_market_log_identity", default=None
    )

    @classmethod
    def current(cls) -> MarketLogIdentity | None:
        return cls._current.get()

    @classmethod
    def identity(cls, config: Any) -> MarketLogIdentity:
        spec = config.MARKET
        profile = getattr(spec, "strategy_profile", "default") or "default"
        label = f"{config.CRYPTO_PAIR} {config.TIMEFRAME}"
        if profile != "default":
            label = f"{label} [{profile}]"
        return MarketLogIdentity(
            market_id=spec.market_id(config.MARKET_TYPE, config.EXCHANGE_SANDBOX),
            label=label,
        )

    @classmethod
    @contextmanager
    def bind(cls, identity: MarketLogIdentity) -> Iterator[None]:
        token: Token[MarketLogIdentity | None] = cls._current.set(identity)
        try:
            yield
        finally:
            cls._current.reset(token)
