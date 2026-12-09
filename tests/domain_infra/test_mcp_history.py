

import asyncio
import sqlite3

import pytest

from src.mcp_tools.history_server import TradeHistoryReader

SCHEMA = """
CREATE TABLE trade_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    symbol TEXT NOT NULL,
    action TEXT NOT NULL,
    confidence TEXT,
    price REAL,
    stop_loss REAL,
    take_profit REAL,
    position_size REAL,
    quote_amount REAL,
    quantity REAL,
    fee REAL,
    reasoning TEXT,
    indicators_json TEXT,
    execution_quality TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
"""

ROWS = [
    ("2026-10-18 04:00:00", "BTC/USDC", "BUY", "HIGH", 82412.23, 83500.0, 80302.84, 0.048, 50.0, 0.0006, 0.03),
    ("2026-10-18 08:00:00", "BTC/USDC", "HOLD", "MEDIUM", 82000.0, None, None, None, None, None, None),
    ("2026-10-17 12:00:00", "ETH/USDC", "SELL", "MEDIUM", 3000.0, 3100.0, 2800.0, 0.03, 30.0, 0.01, 0.02),
]


@pytest.fixture()
def db(tmp_path):
    path = tmp_path / "trade_history.db"
    connection = sqlite3.connect(path)
    connection.executescript(SCHEMA)
    connection.executemany(
        "INSERT INTO trade_history (timestamp, symbol, action, confidence, price, stop_loss, "
        "take_profit, position_size, quote_amount, quantity, fee) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        ROWS,
    )
    connection.commit()
    connection.close()
    return path


@pytest.fixture()
def reader(db):
    return TradeHistoryReader(db)


def test_recent_trades_are_newest_first_and_limited(reader):
    rows = reader.recent_trades(limit=2)

    assert [row["timestamp"] for row in rows] == ["2026-10-18 08:00:00", "2026-10-18 04:00:00"]


def test_filters_by_symbol_and_action(reader):
    assert len(reader.recent_trades(symbol="ETH/USDC")) == 1
    assert len(reader.recent_trades(action="hold")) == 1
    assert reader.recent_trades(symbol="SOL/USDC") == []


def test_limit_is_clamped(reader):
    assert len(reader.recent_trades(limit=10_000)) == 3
    assert len(reader.recent_trades(limit=0)) == 1
    assert len(reader.recent_trades(limit="nonsense")) == 3


def test_decision_stats_counts_actions(reader):
    stats = reader.decision_stats(days=365)

    assert stats["rows"] == 3
    assert stats["by_action"] == {"BUY": 1, "HOLD": 1, "SELL": 1}
    assert stats["last"] == "2026-10-18 08:00:00"


def test_symbol_stats_are_scoped(reader):
    stats = reader.decision_stats(symbol="BTC/USDC", days=365)

    assert stats["rows"] == 2
    assert stats["by_action"] == {"BUY": 1, "HOLD": 1}


def test_missing_database_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError):
        TradeHistoryReader(tmp_path / "missing.db").recent_trades()


def test_connection_refuses_writes(db):
    with TradeHistoryReader(db)._connect_ro() as connection, pytest.raises(sqlite3.OperationalError):
        connection.execute("DELETE FROM trade_history")

def test_a_row_just_outside_the_window_is_not_counted(db):
    from datetime import datetime, timedelta, timezone

    now = datetime.now(timezone.utc)
    edge = (now - timedelta(days=5, hours=6)).isoformat()
    inside = (now - timedelta(days=1)).isoformat()
    connection = sqlite3.connect(db)
    connection.executemany(
        "INSERT INTO trade_history (timestamp, symbol, action, confidence, price) VALUES (?,?,?,?,?)",
        [(edge, "BTC/USDC", "BUY", "HIGH", 80000.0), (inside, "BTC/USDC", "SELL", "HIGH", 81000.0)],
    )
    connection.commit()
    connection.close()

    stats = TradeHistoryReader(db).decision_stats(days=5)

    assert stats["rows"] == 1
    assert stats["by_action"] == {"SELL": 1}


def test_build_server_exposes_the_three_read_tools(tmp_path):
    pytest.importorskip("mcp")
    from src.mcp_tools.history_server import build_server

    server = build_server(tmp_path / "trade_history.db")

    assert sorted(tool.name for tool in asyncio.run(server.list_tools())) == [
        "recent",
        "similar_context",
        "stats",
    ]


def test_the_server_refuses_to_guess_the_ledger_path():
    from src.mcp_tools.history_server import main

    with pytest.raises(SystemExit):
        main([])
