from __future__ import annotations

import time
from collections.abc import Callable
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.app import (
    REFERENCE_TARGET_FUTURE_SKEW_SECONDS,
    CryptoTradingBot,
)


def reference_bot(
    exchange: SimpleNamespace,
    *,
    exchange_id: str | None = "binance",
    sandbox: bool = False,
    symbol: str | None = "BTC/USDC",
    pair: str = "BTC/USDC",
) -> SimpleNamespace:

    return SimpleNamespace(
        current_exchange=exchange,
        current_exchange_id=exchange_id,
        current_symbol=symbol,
        config=SimpleNamespace(
            EXCHANGE_SANDBOX=sandbox,
            CRYPTO_PAIR=pair,
            REFERENCE_PRICE_MAX_AGE_SECONDS=60.0,
        ),
        logger=MagicMock(),
        latest_market_print=lambda: None,
    )


def trade(
    price: float = 50_000.0,
    *,
    age_seconds: float = 0.0,
    symbol: str = "BTC/USDC",
    timestamp: bool = True,
) -> dict:
    values: dict = {"symbol": symbol, "price": price}
    if timestamp:
        values["timestamp"] = int((time.time() - age_seconds) * 1000)
    return values


def exchange_with(trades: list | None = None, error: Exception | None = None) -> SimpleNamespace:

    return SimpleNamespace(
        fetch_trades=AsyncMock(return_value=trades, side_effect=error),
    )


async def test_a_fresh_production_binance_print_supplies_the_price() -> None:
    exchange = exchange_with([trade(50_123.0)])

    price = await CryptoTradingBot.reference_take_profit_price(reference_bot(exchange))

    assert price == 50_123.0


@pytest.mark.parametrize(
    "build_trades",
    [
        pytest.param(list, id="no-trades"),
        pytest.param(
            lambda: [trade(50_000.0, age_seconds=61.0)],
            id="stale-print",
        ),
        pytest.param(
            lambda: [trade(50_000.0, age_seconds=-(REFERENCE_TARGET_FUTURE_SKEW_SECONDS + 1))],
            id="future-print",
        ),
        pytest.param(lambda: [trade(50_000.0, timestamp=False)], id="no-print-timestamp"),
        pytest.param(lambda: [trade(0.0)], id="zero-price"),
        pytest.param(lambda: [trade(-1.0)], id="negative-price"),
        pytest.param(lambda: [trade(50_000.0, symbol="BTC/USDT")], id="another-symbol"),
    ],
)
async def test_only_a_fresh_positive_exact_pair_print_is_usable(
    build_trades: Callable[[], list],
) -> None:
    exchange = exchange_with(build_trades())

    assert await CryptoTradingBot.reference_take_profit_price(reference_bot(exchange)) is None


async def test_a_failed_trade_query_yields_no_price() -> None:
    exchange = exchange_with(error=RuntimeError("binance down"))

    assert await CryptoTradingBot.reference_take_profit_price(reference_bot(exchange)) is None


async def test_a_small_future_clock_skew_is_tolerated() -> None:
    exchange = exchange_with([trade(50_000.0, age_seconds=-REFERENCE_TARGET_FUTURE_SKEW_SECONDS + 1)])

    assert await CryptoTradingBot.reference_take_profit_price(reference_bot(exchange)) == 50_000.0


@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param({"exchange_id": "kucoin"}, id="not-the-binance-venue"),
        pytest.param({"exchange_id": None}, id="venue-unknown"),
        pytest.param({"sandbox": True}, id="sandbox-data"),
        pytest.param({"symbol": "BTC/USDT"}, id="another-symbol"),
        pytest.param({"symbol": None}, id="symbol-unset"),
        pytest.param({"pair": "ETH/USDC"}, id="another-configured-pair"),
    ],
)
async def test_no_network_probe_without_the_exact_production_binance_context(
    overrides: dict,
) -> None:
    exchange = exchange_with([trade(50_000.0)])
    bot = reference_bot(exchange, **overrides)

    assert await CryptoTradingBot.reference_take_profit_price(bot) is None
    exchange.fetch_trades.assert_not_awaited()
