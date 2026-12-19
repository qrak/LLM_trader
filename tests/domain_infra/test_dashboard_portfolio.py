import pytest
from fastapi.testclient import TestClient

from src.dashboard.portfolio import PortfolioProjection
from tests.domain_infra.test_dashboard_markets import ID_A, ID_B, _two_markets


def _pair(market_id, pair, *, position=None, trades=0, win_rate=None):
    return {
        "market_id": market_id,
        "pair": pair,
        "timeframe": "1h",
        "exchange": "binance",
        "provider": "googleai",
        "active": True,
        "trades": trades,
        "win_rate": win_rate,
        "realized_pnl_quote": 0.0,
        "realized_pnl_pct": 0.0,
        "open_position": position,
    }


def _report(pairs, *, trades=0):
    return {
        "generated_at": "2026-01-02T00:00:00+00:00",
        "account": {
            "initial_capital": 1000.0,
            "current_capital": 1000.0,
            "allocated_quote": 350.0,
            "available_quote": 650.0,
            "realized_pnl_quote": 0.0,
            "realized_pnl_pct": 0.0,
        },
        "stats": {"total_trades": trades, "win_rate": None, "profit_factor": None, "max_drawdown_pct": None},
        "pairs": pairs,
    }


def test_portfolio_projects_net_unrealized_pnl_and_totals():
    projection = PortfolioProjection({"a": 0.001})
    report = _report([
        _pair("a", "BTC/USDC", position={
            "side": "LONG", "entry_price": 100.0, "size": 2.0, "quote_amount": 200.0,
            "entry_fee": 0.1, "paper": True,
        }),
        _pair("b", "ETH/USDC", position={
            "side": "SHORT", "entry_price": 50.0, "size": 3.0, "quote_amount": 150.0,
        }),
        _pair("c", "SOL/USDC"),
    ])
    quotes = {
        "a": {"price": 110.0, "price_at": "2026-01-02T00:00:00+00:00", "stale": False, "next_check_utc": None},
        "b": {"price": 45.0, "price_at": None, "stale": False, "next_check_utc": None},
    }

    portfolio = projection.build(report, quotes, costs_total=0.25)

    rows = {row["market_id"]: row for row in portfolio["markets"]}
    assert rows["a"]["unrealized_pnl_quote"] == pytest.approx(20.0 - 0.1 - 0.22)
    assert rows["a"]["unrealized_pnl_pct"] == pytest.approx((20.0 - 0.32) / 200.0 * 100)
    assert rows["b"]["unrealized_pnl_quote"] == pytest.approx(15.0)
    assert rows["b"]["unrealized_pnl_pct"] == pytest.approx(10.0)
    assert rows["c"]["open"] is False
    assert rows["c"]["unrealized_pnl_quote"] is None
    assert [row["market_id"] for row in portfolio["markets"]][-1] == "c"
    totals = portfolio["totals"]
    assert totals["unrealized_pnl_quote"] == pytest.approx(34.68)
    assert totals["unrealized_pnl_pct"] == pytest.approx(34.68 / 350.0 * 100)
    assert totals["equity_quote"] == pytest.approx(1034.68)
    assert totals["total_return_pct"] == pytest.approx(3.468)
    assert totals["win_rate"] is None
    assert totals["profit_factor"] is None
    assert totals["max_drawdown_pct"] is None
    assert totals["model_spend"] == pytest.approx(0.25)
    assert portfolio["open_count"] == 2
    assert portfolio["unpriced_count"] == 0
    assert portfolio["as_of"] == "2026-01-02T00:00:00+00:00"
    assert portfolio["stale"] is False


def test_portfolio_marks_missing_or_stale_prices_without_inventing_a_total():
    projection = PortfolioProjection({"a": 0.0})
    report = _report([
        _pair("a", "BTC/USDC", position={"side": "LONG", "entry_price": 100.0, "size": 1.0}),
        _pair("b", "ETH/USDC", position={"side": "LONG", "entry_price": 50.0, "size": 1.0}),
    ])
    stale_quotes = {
        "a": {"price": 120.0, "price_at": "2026-01-01T00:00:00+00:00", "stale": True},
        "b": {"price": 55.0, "price_at": "2026-01-02T00:00:00+00:00", "stale": False},
    }

    stale = projection.build(report, stale_quotes)
    assert stale["stale"] is True
    assert stale["totals"]["unrealized_pnl_quote"] == pytest.approx(25.0)
    assert stale["totals"]["equity_quote"] == pytest.approx(1025.0)

    unpriced = projection.build(report, {"a": stale_quotes["a"]})
    rows = {row["market_id"]: row for row in unpriced["markets"]}
    assert rows["a"]["stale"] is True
    assert rows["b"]["unrealized_pnl_quote"] is None
    assert rows["b"]["priced"] is False
    assert unpriced["unpriced_count"] == 1
    assert unpriced["totals"]["unrealized_pnl_quote"] == pytest.approx(20.0)
    assert unpriced["totals"]["unrealized_pnl_pct"] == pytest.approx(20.0 / 100.0 * 100)
    assert unpriced["totals"]["equity_quote"] is None


def test_portfolio_keeps_account_equity_when_nothing_is_open():
    projection = PortfolioProjection({})
    report = _report([_pair("a", "BTC/USDC", trades=2, win_rate=0.5)], trades=2)
    report["stats"].update({"profit_factor": 1.5, "max_drawdown_pct": 4.2, "win_rate": 0.5})

    portfolio = projection.build(report, {})

    totals = portfolio["totals"]
    assert portfolio["open_count"] == 0
    assert portfolio["unpriced_count"] == 0
    assert totals["unrealized_pnl_quote"] is None
    assert totals["unrealized_pnl_pct"] is None
    assert totals["equity_quote"] == pytest.approx(1000.0)
    assert totals["closed_trades"] == 2
    assert totals["win_rate"] == pytest.approx(0.5)
    assert totals["profit_factor"] == pytest.approx(1.5)
    assert totals["max_drawdown_pct"] == pytest.approx(4.2)


def test_price_publish_pushes_updated_portfolio_to_the_root_stream(tmp_path):
    server, panel_a, panel_b = _two_markets(tmp_path)
    with (
        TestClient(server.app) as client,
        client.websocket_connect("/ws?tab=trading") as socket,
    ):
        for _ in range(4):
            socket.receive_json()
        client.portal.call(panel_a.dashboard_state.update_price, 52000.0)
        client.portal.call(panel_b.dashboard_state.update_price, 3100.0)
        client.portal.call(panel_a.dashboard_state.broadcast_price, 52000.0, "2026-01-02T00:00:00+00:00")
        pushed = socket.receive_json()
    assert pushed["type"] == "portfolio"
    rows = {row["market_id"]: row for row in pushed["data"]["markets"]}
    assert rows[ID_A]["live_price"] == pytest.approx(52000.0)
    assert rows[ID_A]["unrealized_pnl_quote"] == pytest.approx(20.0)
    assert rows[ID_B]["live_price"] == pytest.approx(3100.0)
