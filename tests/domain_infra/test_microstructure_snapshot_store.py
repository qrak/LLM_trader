from __future__ import annotations

import json

from src.utils.microstructure_snapshot_store import MicrostructureSnapshotStore
from tests.conftest import null_logger


def make_store(tmp_path, name="store.json"):

    store = MicrostructureSnapshotStore(null_logger(), str(tmp_path))
    store.path = tmp_path / name
    return store


def test_snapshots_round_trip_through_the_file(tmp_path):

    store = make_store(tmp_path)
    snapshots = {"BTC/USDC": {"timestamp": "2026-12-07T01:00:00Z", "order_book": {"imbalance": 0.12}}}

    store.save(snapshots)

    assert store.load() == snapshots


def test_a_missing_file_loads_as_empty(tmp_path):

    assert make_store(tmp_path).load() == {}


def test_a_corrupt_file_loads_as_empty_and_is_replaced(tmp_path):

    store = make_store(tmp_path)
    store.path.write_text("{not json", encoding="utf-8")

    assert store.load() == {}

    store.save({"BTC/USDC": {"order_book": {"imbalance": 0.2}}})
    assert store.load() == {"BTC/USDC": {"order_book": {"imbalance": 0.2}}}


def test_non_finite_numbers_do_not_break_the_save(tmp_path):

    store = make_store(tmp_path)
    store.save({"BTC/USDC": {"order_book": {"imbalance": float("nan")}}})

    stored = json.loads(store.path.read_text(encoding="utf-8"))
    assert stored["BTC/USDC"]["order_book"]["imbalance"] is None
