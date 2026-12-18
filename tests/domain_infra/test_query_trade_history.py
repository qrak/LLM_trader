from __future__ import annotations

import sqlite3

from scripts import market_paths
from scripts.query_trade_history import main
from src.config.markets import MarketSpec
from src.utils.market_registry import MarketRegistry


def seed_market_databases(tmp_path):
    root = tmp_path / "data"
    registry = MarketRegistry(root, "spot", False)
    specs = (
        MarketSpec("BTC/USDC", "4h", "binance", "default"),
        MarketSpec("ETH/USDC", "1h", "binance", "default"),
    )
    registry.record_active(list(specs))
    for spec, symbol in zip(specs, ("BTC/USDC", "ETH/USDC")):
        trading = registry.market_dir(registry.market_id(spec)) / "trading"
        trading.mkdir(parents=True)
        connection = sqlite3.connect(trading / "trade_history.db")
        connection.execute(
            "create table trade_history (id integer primary key, timestamp text, symbol text, action text)"
        )
        connection.execute(
            "insert into trade_history (timestamp, symbol, action) values (?, ?, ?)",
            ("2026-12-01T00:00:00+00:00", symbol, "BUY"),
        )
        connection.commit()
        connection.close()
    return root


def test_two_markets_require_market_and_query_the_selected_ledger(tmp_path, monkeypatch, capsys):
    root = seed_market_databases(tmp_path)
    monkeypatch.setattr(market_paths, "DATA_ROOT", root)

    assert main(["stats"]) == 2

    captured = capsys.readouterr()
    assert captured.out == ""
    assert "--market" in captured.err
    assert "BTC/USDC 4h" in captured.err and "ETH/USDC 1h" in captured.err

    assert main(["stats", "--market", "eth/usdc 1h"]) == 0

    output = capsys.readouterr().out
    assert "ETH/USDC" in output
    assert "BTC/USDC" not in output
