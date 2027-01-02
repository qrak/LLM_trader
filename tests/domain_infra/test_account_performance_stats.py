from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from src.trading.account import TradingAccountService


class FakePersistence:
    def __init__(self, history=None):
        self.history = list(history or [])

    def load_trade_history(self, limit=None):
        return list(self.history)

    def load_position(self, *, strict=False):
        return None


def make_account():
    return TradingAccountService(
        logger=SimpleNamespace(info=lambda *a, **k: None, warning=lambda *a, **k: None),
        exchange="binance",
        market_type="spot",
        sandbox=False,
        initial_capital=10000.0,
    )


def closed_trade(entry_at: datetime, exit_at: datetime, pnl: float, quantity: float = 1.0) -> list[dict]:
    return [
        {
            "timestamp": entry_at.isoformat(),
            "symbol": "BTC/USDC",
            "action": "BUY",
            "price": 100.0,
            "quantity": quantity,
            "quote_amount": 100.0,
            "position_size": 0.01,
            "execution_quality": {"eligible": True, "paper": False},
        },
        {
            "timestamp": exit_at.isoformat(),
            "symbol": "BTC/USDC",
            "action": "CLOSE",
            "price": 100.0 + pnl / quantity,
            "quantity": quantity,
            "fee": 0.0,
            "reasoning": "close",
            "execution_quality": {"eligible": True, "paper": False},
        },
    ]


NEW_FIELDS = (
    "equity_peak",
    "best_trade_usd",
    "worst_trade_usd",
    "avg_trade_usd",
    "avg_trade_duration_seconds",
    "first_entry_at",
    "last_exit_at",
    "trading_span_seconds",
    "exposure_pct",
)


def test_account_report_stats_cover_full_history_beyond_the_twenty_five_trade_limit():
    account = make_account()
    start = datetime(2026, 1, 1, tzinfo=UTC)
    history = []
    for index in range(30):
        entry_at = start + timedelta(hours=index * 2)
        exit_at = entry_at + timedelta(hours=1)
        history.extend(closed_trade(entry_at, exit_at, pnl=float(index - 10)))
    account.register(
        market_id="btc", pair="BTC/USDC", timeframe="4h",
        persistence=FakePersistence(history),
    )

    stats = account.report()["stats"]

    assert stats["total_trades"] == 30
    assert stats["best_trade_usd"] == pytest.approx(19.0)
    assert stats["worst_trade_usd"] == pytest.approx(-10.0)
    assert stats["avg_trade_usd"] == pytest.approx(4.5)
    assert stats["avg_trade_duration_seconds"] == pytest.approx(3600.0)
    assert stats["first_entry_at"] == (start).isoformat()
    assert stats["last_exit_at"] == (start + timedelta(hours=59)).isoformat()
    assert stats["trading_span_seconds"] == pytest.approx(59 * 3600)
    assert stats["exposure_pct"] == pytest.approx(30 / 59 * 100, abs=0.01)
    assert stats["equity_peak"] == pytest.approx(10135.0)


def test_account_report_stats_use_union_of_overlapping_entry_intervals():
    account = make_account()
    start = datetime(2026, 2, 1, tzinfo=UTC)
    btc = closed_trade(start, start + timedelta(hours=4), pnl=10.0)
    btc += closed_trade(start + timedelta(hours=8), start + timedelta(hours=10), pnl=-2.0)
    eth = closed_trade(start + timedelta(hours=2), start + timedelta(hours=6), pnl=4.0)
    account.register(
        market_id="btc", pair="BTC/USDC", timeframe="4h",
        persistence=FakePersistence(btc),
    )
    account.register(
        market_id="eth", pair="ETH/USDC", timeframe="1h",
        persistence=FakePersistence(eth),
    )

    stats = account.report()["stats"]

    assert stats["first_entry_at"] == start.isoformat()
    assert stats["last_exit_at"] == (start + timedelta(hours=10)).isoformat()
    assert stats["trading_span_seconds"] == pytest.approx(10 * 3600)
    assert stats["exposure_pct"] == pytest.approx(80.0)
    assert stats["avg_trade_duration_seconds"] == pytest.approx((4 + 4 + 2) / 3 * 3600)


def test_account_report_stats_are_null_without_closed_trades():
    account = make_account()

    stats = account.report()["stats"]

    assert all(stats[field] is None for field in NEW_FIELDS)


def test_account_report_equity_peak_never_drops_below_initial_capital():
    account = make_account()
    start = datetime(2026, 3, 1, tzinfo=UTC)
    history = closed_trade(start, start + timedelta(hours=1), pnl=-500.0, quantity=20.0)
    account.register(
        market_id="btc", pair="BTC/USDC", timeframe="4h",
        persistence=FakePersistence(history),
    )

    report = account.report()

    assert report["stats"]["equity_peak"] == pytest.approx(10000.0)
    assert max(point["value"] for point in report["equity"]) == pytest.approx(10000.0)


def test_account_report_temporal_metrics_are_null_when_dates_are_missing_or_inverted():
    account = make_account()
    start = datetime(2026, 4, 1, tzinfo=UTC)
    history = closed_trade(start, start + timedelta(hours=2), pnl=10.0)
    invalid = closed_trade(start, start + timedelta(hours=3), pnl=5.0)
    invalid[0]["timestamp"] = None
    history.extend(invalid)
    inverted = closed_trade(start + timedelta(hours=5), start + timedelta(hours=4), pnl=7.0)
    history.extend(inverted)
    account.register(
        market_id="btc", pair="BTC/USDC", timeframe="4h",
        persistence=FakePersistence(history),
    )

    stats = account.report()["stats"]

    assert stats["total_trades"] == 3
    assert stats["best_trade_usd"] == pytest.approx(10.0)
    assert stats["worst_trade_usd"] == pytest.approx(5.0)
    assert stats["avg_trade_usd"] == pytest.approx(22.0 / 3)
    assert stats["avg_trade_duration_seconds"] is None
    assert stats["first_entry_at"] is None
    assert stats["last_exit_at"] is None
    assert stats["trading_span_seconds"] is None
    assert stats["exposure_pct"] is None


async def test_account_route_returns_unfiltered_stats_keys():
    from fastapi import APIRouter, FastAPI
    from fastapi.testclient import TestClient

    account = make_account()
    start = datetime(2026, 5, 1, tzinfo=UTC)
    history = closed_trade(start, start + timedelta(hours=1), pnl=12.0)
    account.register(
        market_id="btc", pair="BTC/USDC", timeframe="4h",
        persistence=FakePersistence(history),
    )
    app = FastAPI()
    router = APIRouter(prefix="/api/performance")
    router.add_api_route("/account", lambda: account.report(), methods=["GET"])
    app.include_router(router)

    with TestClient(app) as client:
        payload = client.get("/api/performance/account").json()

    for field in NEW_FIELDS:
        assert field in payload["stats"]
