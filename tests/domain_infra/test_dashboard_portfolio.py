import pytest
from fastapi.testclient import TestClient

from src.dashboard.portfolio import PortfolioProjection
from tests.domain_infra.test_dashboard_markets import (
    ID_A,
    ID_B,
    _config,
    _panel,
    _server,
    _two_markets,
)


class _FakeAccount:
    def __init__(self, report):
        self._report = report
        self.calls = 0

    def report(self):
        self.calls += 1
        return self._report


def _account_report(initial, current, realized, pairs, *, trades, winning, losing, win_rate, profit_factor):
    return {
        "generated_at": "2026-01-02T00:00:00+00:00",
        "account": {
            "exchange": "binance",
            "market_type": "spot",
            "sandbox": False,
            "initial_capital": initial,
            "current_capital": current,
            "realized_pnl_quote": realized,
            "realized_pnl_pct": realized / initial * 100 if initial > 0 else 0.0,
            "allocated_quote": 0.0,
            "available_quote": current,
            "open_positions": [],
        },
        "stats": {
            "total_trades": trades,
            "winning_trades": winning,
            "losing_trades": losing,
            "win_rate": win_rate,
            "profit_factor": profit_factor,
            "max_drawdown_pct": 0.0,
            "total_pnl_quote": realized,
            "gross_profit_quote": max(realized, 0),
            "gross_loss_quote": max(-realized, 0),
            "total_pnl_pct": realized / initial * 100 if initial > 0 else 0.0,
        },
        "pairs": pairs,
        "equity": [],
        "trades": [],
    }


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


def test_combined_profit_factor_counts_both_sides_of_a_break_even_account():
    first = _account_report(1000, 1000, 0, [], trades=2, winning=1, losing=1, win_rate=50, profit_factor=1)
    first["stats"].update(gross_profit_quote=10, gross_loss_quote=10)
    second = _account_report(1000, 1005, 5, [], trades=1, winning=1, losing=0, win_rate=100, profit_factor=None)
    merged = PortfolioProjection.merge_reports([first, second])
    assert merged["stats"]["profit_factor"] == 1.5


def test_global_portfolio_merges_every_account_and_view_uses_selected_account(tmp_path):
    inactive_id = "d" * 64
    pair_a = _pair(ID_A, "BTC/USDC", trades=1, win_rate=100.0)
    pair_a.update(realized_pnl_quote=10.0, realized_pnl_pct=1.0)
    pair_history = _pair(inactive_id, "SOL/USDC", trades=1, win_rate=100.0)
    pair_history.update(active=False, realized_pnl_quote=5.0, realized_pnl_pct=0.5)
    pair_b = _pair(ID_B, "ETH/USDC", trades=1, win_rate=0.0)
    pair_b.update(realized_pnl_quote=-5.0, realized_pnl_pct=-0.5)
    account_a = _FakeAccount(_account_report(
        1000.0, 1015.0, 15.0, [pair_a, pair_history],
        trades=2, winning=2, losing=0, win_rate=100.0, profit_factor=None,
    ))
    account_b = _FakeAccount(_account_report(
        1000.0, 995.0, -5.0, [pair_b],
        trades=1, winning=0, losing=1, win_rate=0.0, profit_factor=0.0,
    ))
    config_a = _config(
        tmp_path / "a", CRYPTO_PAIR="BTC/USDC", TIMEFRAME="4h", PROVIDER="googleai", EXCHANGE="binance"
    )
    config_b = _config(
        tmp_path / "b", CRYPTO_PAIR="ETH/USDC", TIMEFRAME="1h", PROVIDER="deepseek", EXCHANGE="kucoin"
    )
    panel_a = _panel(ID_A, config_a, account=account_a)
    panel_b = _panel(ID_B, config_b, account=account_b)
    server = _server(tmp_path, [panel_a, panel_b])

    with TestClient(server.app) as client, client.websocket_connect(
        f"/ws?tab=trading&market={ID_A}&frame=4h"
    ) as socket:
        messages = [socket.receive_json() for _ in range(4)]
        assert [message["type"] for message in messages] == ["bootstrap", "portfolio", "market", "view"]
        bootstrap, portfolio, _market, view = (message["data"] for message in messages)
        assert [row["market_id"] for row in bootstrap["markets"]] == [ID_A, ID_B]
        assert {row["market_id"] for row in portfolio["markets"]} == {ID_A, ID_B, inactive_id}
        historical = next(row for row in portfolio["markets"] if row["market_id"] == inactive_id)
        assert historical["active"] is False
        assert historical["realized_pnl_quote"] == pytest.approx(5.0)
        totals = portfolio["totals"]
        assert totals["initial_capital"] == pytest.approx(2000.0)
        assert totals["current_capital"] == pytest.approx(2010.0)
        assert totals["realized_pnl_quote"] == pytest.approx(10.0)
        assert totals["closed_trades"] == 3
        assert totals["win_rate"] == pytest.approx(200.0 / 3.0)
        assert totals["profit_factor"] == pytest.approx(3.0)
        assert view["account"]["account"]["current_capital"] == pytest.approx(1015.0)
        assert {row["market_id"] for row in view["account"]["pairs"]} == {ID_A, inactive_id}
        socket.send_json({"type": "select", "tab": "trading", "market": ID_B, "frame": "1h"})
        selection, _market, selected_view = (socket.receive_json() for _ in range(3))
        assert selection["data"]["market_id"] == ID_B
        assert selected_view["data"]["account"]["account"]["current_capital"] == pytest.approx(995.0)
        assert [row["market_id"] for row in selected_view["data"]["account"]["pairs"]] == [ID_B]
    assert account_a.calls >= 2 and account_b.calls >= 2
