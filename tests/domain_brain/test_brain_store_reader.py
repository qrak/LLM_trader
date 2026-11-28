

import sqlite3
from pathlib import Path

from src.trading.brain_store_reader import BrainStoreReader


def build_store(root: Path, name: str = "brain_BTC_USDC_4h") -> Path:

    brain_dir = root / name
    brain_dir.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(brain_dir / "chroma.sqlite3")
    connection.executescript(
        """
        CREATE TABLE collections (id TEXT PRIMARY KEY, name TEXT NOT NULL);
        CREATE TABLE segments (id TEXT PRIMARY KEY, collection TEXT NOT NULL);
        CREATE TABLE embeddings (id INTEGER PRIMARY KEY, segment_id TEXT NOT NULL, embedding_id TEXT NOT NULL);
        CREATE TABLE embedding_metadata (
            id INTEGER, key TEXT NOT NULL, string_value TEXT, int_value INTEGER,
            float_value REAL, bool_value INTEGER, PRIMARY KEY (id, key)
        );
        INSERT INTO collections VALUES ('c1', 'trading_experiences');
        INSERT INTO collections VALUES ('c2', 'semantic_rules');
        INSERT INTO segments VALUES ('s1', 'c1');
        INSERT INTO segments VALUES ('s2', 'c2');
        INSERT INTO embeddings VALUES (1, 's1', 'e1');
        INSERT INTO embeddings VALUES (2, 's1', 'e2');
        INSERT INTO embeddings VALUES (3, 's2', 'e3');
        INSERT INTO embedding_metadata VALUES (1, 'outcome', 'WIN', NULL, NULL, NULL);
        INSERT INTO embedding_metadata VALUES (1, 'direction', 'LONG', NULL, NULL, NULL);
        INSERT INTO embedding_metadata VALUES (1, 'pnl_pct', NULL, NULL, 2.5, NULL);
        INSERT INTO embedding_metadata VALUES (1, 'adx_at_entry', NULL, NULL, 24.5, NULL);
        INSERT INTO embedding_metadata VALUES (2, 'outcome', 'UPDATE', NULL, NULL, NULL);
        INSERT INTO embedding_metadata VALUES (2, 'direction', 'SHORT', NULL, NULL, NULL);
        INSERT INTO embedding_metadata VALUES (3, 'outcome', 'WIN', NULL, NULL, NULL);
        """
    )
    connection.commit()
    connection.close()
    return brain_dir


def test_experiences_pivot_metadata_and_skip_updates(tmp_path):
    build_store(tmp_path)

    experiences = BrainStoreReader(tmp_path / "brain_BTC_USDC_4h").experiences()

    assert len(experiences) == 1
    assert experiences[0]["outcome"] == "WIN"
    assert experiences[0]["direction"] == "LONG"
    assert experiences[0]["pnl_pct"] == 2.5
    assert experiences[0]["adx_at_entry"] == 24.5


def test_experiences_include_updates_on_request(tmp_path):
    build_store(tmp_path)

    experiences = BrainStoreReader(tmp_path / "brain_BTC_USDC_4h").experiences(include_updates=True)

    assert len(experiences) == 2


def test_missing_database_returns_no_experiences(tmp_path):
    assert BrainStoreReader(tmp_path / "absent").experiences() == []


def test_latest_picks_the_newest_brain_directory(tmp_path):
    build_store(tmp_path / "one", name="brain_OLD")
    build_store(tmp_path / "two", name="brain_NEW")

    reader = BrainStoreReader.latest(tmp_path / "two")

    assert reader is not None
    assert reader.brain_dir.name == "brain_NEW"
    assert BrainStoreReader.latest(tmp_path / "empty") is None
