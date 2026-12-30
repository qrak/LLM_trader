from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.managers.persistence_manager import PersistenceManager
from src.trading.executor_reconciliation import position_identity
from src.trading.trading_strategy import TradingStrategy
from tests.conftest import (
    make_config,
    make_position,
    mock_brain,
    mock_statistics,
    null_logger,
)


def _persistence(tmp_path: Path) -> PersistenceManager:
    return PersistenceManager(null_logger(), str(tmp_path))


def test_a_position_file_without_symbol_is_rejected_not_given_a_pair(tmp_path: Path) -> None:
    import json

    persistence = _persistence(tmp_path)
    persistence.save_position(make_position(), strict=True)
    data = json.loads(persistence.positions_file.read_text(encoding="utf-8"))
    del data["symbol"]
    persistence.positions_file.write_text(json.dumps(data), encoding="utf-8")

    restarted = _persistence(tmp_path)
    assert restarted.load_position() is None
    with pytest.raises(KeyError, match="symbol"):
        restarted.load_position(strict=True)


def _strategy(persistence: PersistenceManager, *, executor_enabled: bool = False) -> TradingStrategy:
    return TradingStrategy(
        logger=null_logger(),
        persistence=persistence,
        brain_service=mock_brain(),
        statistics_service=mock_statistics(),
        memory_service=MagicMock(),
        risk_manager=MagicMock(),
        config=make_config(
            PAPER_MODE=not executor_enabled,
            EXECUTOR_API_ENABLED=executor_enabled,
            BOT_INTENT_JOURNAL_PATH=str(persistence.data_dir / "bot_position_intents.jsonl"),
        ),
    )


def test_adoption_survives_reload_and_blocks_executor(tmp_path: Path) -> None:
    position = make_position()
    _persistence(tmp_path).save_position(position, strict=True)
    assert _strategy(_persistence(tmp_path)).current_position.paper is True
    restored = _persistence(tmp_path).load_position()
    assert restored is not None and restored.paper is True
    assert position_identity(restored) == position_identity(position)
    with pytest.raises(RuntimeError, match="paper-created position"):
        _strategy(_persistence(tmp_path), executor_enabled=True)


async def test_restart_recovers_the_first_close_without_rebooking(tmp_path: Path, monkeypatch) -> None:
    persistence = _persistence(tmp_path)
    position = make_position(paper=True, entry_price=100, stop_loss=95)
    persistence.save_position(position, strict=True)
    strategy = _strategy(persistence)
    original_save = persistence.save_position

    def fail_clear(position, *, strict=False):
        if position is None:
            raise OSError("simulated interruption clearing the position")
        original_save(position, strict=strict)

    monkeypatch.setattr(persistence, "save_position", fail_clear)
    with pytest.raises(OSError, match="simulated interruption"):
        await strategy._book_paper_exit("stop_loss", 94)
    assert persistence.sqlite_history.count(action="CLOSE_LONG") == 1
    assert persistence.positions_file.exists()

    restarted_persistence = _persistence(tmp_path)
    restarted = _strategy(restarted_persistence)
    assert restarted.current_position is None
    assert restarted_persistence.load_position() is None
    assert await restarted._book_paper_exit("analysis_signal", 92) is None
    rows = restarted_persistence.sqlite_history.query(action="CLOSE_LONG")
    assert [row["price"] for row in rows] == pytest.approx([94 * (1 - 0.0005)])
    key = restarted.intent_identity("CLOSE", position.symbol, position_id=position_identity(position))
    intent = restarted.position_intents().get(key)
    assert intent is not None and intent.state == "confirmed"
    assert intent.payload["local_exit_reason"] == "stop_loss"
    assert intent.payload["observed_price"] == pytest.approx(94 * (1 - 0.0005))


async def test_failed_sqlite_close_does_not_confirm_or_clear_position(tmp_path: Path) -> None:
    persistence = _persistence(tmp_path)
    position = make_position(paper=True)
    persistence.save_position(position, strict=True)
    strategy = _strategy(persistence)
    with closing(sqlite3.connect(tmp_path / "trade_history.db")) as conn:
        conn.execute(
            "CREATE TRIGGER stop_paper_close BEFORE INSERT ON paper_closes "
            "BEGIN SELECT RAISE(ABORT, 'simulated SQLite failure'); END"
        )
    with pytest.raises(RuntimeError, match="Failed to save trade decision"):
        await strategy._book_paper_exit("stop_loss", 94)
    key = strategy.intent_identity("CLOSE", position.symbol, position_id=position_identity(position))
    assert strategy.position_intents().get(key) is None
    assert _persistence(tmp_path).load_position() is not None
    assert persistence.sqlite_history.count(action="CLOSE_LONG") == 0
