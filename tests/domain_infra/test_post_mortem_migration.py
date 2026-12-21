import sqlite3
from unittest.mock import MagicMock

import pytest

from scripts.migrate_post_mortem_conditions import PostMortemConditionMigrator
from src.managers.post_mortem_repository import PostMortemRepository


def old_database(path):
    connection = sqlite3.connect(str(path))
    connection.executescript("""
        CREATE TABLE trade_post_mortem (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            trade_id INTEGER,
            symbol TEXT NOT NULL,
            direction TEXT,
            verdict TEXT NOT NULL,
            llm_analysis TEXT NOT NULL,
            expected_vs_actual TEXT,
            lesson_learned TEXT NOT NULL,
            pnl_pct REAL,
            close_reason TEXT,
            created_at TEXT NOT NULL DEFAULT (datetime('now'))
        );
        INSERT INTO trade_post_mortem (trade_id, symbol, direction, verdict, llm_analysis, lesson_learned)
        VALUES (1, 'BTC/USDC', 'LONG', 'good_exit', 'analysis', 'lesson');
    """)
    connection.commit()
    connection.close()


def test_migrator_dry_run_apply_and_noop_second_run(tmp_path):
    database = tmp_path / "trade_history.db"
    old_database(database)
    migrator = PostMortemConditionMigrator(database)

    dry = migrator.inspect()
    assert dry["table"] is True
    assert set(dry["missing"]) == {
        "trend_direction", "adx_at_entry", "rsi_at_entry",
        "atr_percentage_at_entry", "volatility_level", "choppiness_at_entry",
    }
    assert dry["rows"] == 1
    with sqlite3.connect(str(database)) as connection:
        before = {row[1] for row in connection.execute("PRAGMA table_info(trade_post_mortem)")}
    assert "adx_at_entry" not in before

    applied = migrator.apply()
    assert applied["changed"] is True
    assert applied["backup"] and (tmp_path / applied["backup"].split("/")[-1]).is_file()
    second = migrator.apply()
    assert second["changed"] is False
    with sqlite3.connect(str(database)) as connection:
        columns = {row[1] for row in connection.execute("PRAGMA table_info(trade_post_mortem)")}
        rows = connection.execute("SELECT COUNT(*) FROM trade_post_mortem").fetchone()[0]
    assert migrator.inspect()["missing"] == []
    assert "adx_at_entry" in columns
    assert rows == 1


def test_migrator_skips_database_without_post_mortem_table(tmp_path):
    database = tmp_path / "other.db"
    sqlite3.connect(str(database)).close()
    report = PostMortemConditionMigrator(database).apply()
    assert report["table"] is False
    assert report["changed"] is False


def test_repository_refuses_unmigrated_database_with_migration_command(tmp_path):
    database = tmp_path / "trade_history.db"
    old_database(database)

    with pytest.raises(RuntimeError, match="migrate_post_mortem_conditions.py --apply"):
        PostMortemRepository(logger=MagicMock(), db_path=str(database))

    PostMortemConditionMigrator(database).apply()
    repository = PostMortemRepository(logger=MagicMock(), db_path=str(database))
    assert repository.get_recent_post_mortems(limit=5)[0]["verdict"] == "good_exit"
