from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from scripts import market_paths
from scripts.snapshot_results import LedgerSnapshot, main
from src.config.markets import MarketSpec
from src.utils.market_registry import MarketRegistry


def build_ledger(root: Path) -> Path:
    ledger = root / "trading"
    (ledger / "metrics").mkdir(parents=True)
    (ledger / "statistics.json").write_text(json.dumps({"total_trades": 3}), encoding="utf-8")
    (ledger / "api_costs.json").write_text(json.dumps({"deepseek": {"total_cost": 1.5}}), encoding="utf-8")
    (ledger / "metrics" / "cycles.jsonl").write_text('{"signal": "HOLD"}\n', encoding="utf-8")
    with sqlite3.connect(ledger / "trade_history.db") as connection:
        connection.execute("CREATE TABLE trade_history (id INTEGER PRIMARY KEY, action TEXT)")
        connection.execute("INSERT INTO trade_history (action) VALUES ('HOLD')")
    return ledger


def test_snapshot_writes_a_verifiable_copy(tmp_path: Path) -> None:
    source = build_ledger(tmp_path)
    target = tmp_path / "results" / "2026-11-12"

    manifest = LedgerSnapshot(source, target).write()

    assert set(manifest["files"]) == {
        "statistics.json",
        "api_costs.json",
        "metrics/cycles.jsonl",
        "trade_history.db",
    }
    assert all(entry["bytes"] > 0 for entry in manifest["files"].values())
    assert (target / "manifest.json").exists()
    assert LedgerSnapshot(source, target).verify() == []


def test_snapshot_drops_the_private_cycle_fields(tmp_path: Path) -> None:
    source = build_ledger(tmp_path)
    (source / "metrics" / "cycles.jsonl").write_text(
        '{"signal": "HOLD", "cache_read_tokens": 4000, "cache_write_tokens": 10, "confidence": 70}\n',
        encoding="utf-8",
    )
    target = tmp_path / "snapshot"

    LedgerSnapshot(source, target).write()

    published = json.loads((target / "metrics" / "cycles.jsonl").read_text(encoding="utf-8").strip())
    assert published == {"signal": "HOLD"}


def test_snapshot_copies_the_database_rows(tmp_path: Path) -> None:
    source = build_ledger(tmp_path)
    target = tmp_path / "snapshot"

    LedgerSnapshot(source, target).write()

    with sqlite3.connect(target / "trade_history.db") as connection:
        assert connection.execute("SELECT action FROM trade_history").fetchall() == [("HOLD",)]


def test_verify_reports_changed_and_extra_files(tmp_path: Path) -> None:
    source = build_ledger(tmp_path)
    target = tmp_path / "snapshot"
    LedgerSnapshot(source, target).write()
    (target / "statistics.json").write_text(json.dumps({"total_trades": 99}), encoding="utf-8")
    (target / "stray.txt").write_text("x", encoding="utf-8")

    problems = LedgerSnapshot(source, target).verify()

    assert "statistics.json: sha256 differs from the manifest" in problems
    assert "stray.txt: not in the manifest" in problems


def test_snapshot_refuses_a_missing_ledger_file(tmp_path: Path) -> None:
    source = build_ledger(tmp_path)
    (source / "api_costs.json").unlink()

    with pytest.raises(FileNotFoundError, match="api_costs.json"):
        LedgerSnapshot(source, tmp_path / "snapshot").write()


def test_snapshot_drops_the_private_cycle_scores(tmp_path: Path) -> None:
    source = build_ledger(tmp_path)
    journal = source / "metrics" / "cycles.jsonl"
    journal.write_text(
        json.dumps(
            {
                "signal": "HOLD",
                "confidence": 68,
                "confluence_factors": {"pattern_quality": 90.0},
                "ev_diagnostics": {"scenarios": [{"side": "SHORT", "net_ev": 0.42}]},
            }
        )
        + "\n"
        + json.dumps({"signal": "BUY", "news": {"query": "btc"}})
        + "\n",
        encoding="utf-8",
    )
    target = tmp_path / "snapshot"

    LedgerSnapshot(source, target).write()

    assert "confidence" in journal.read_text(encoding="utf-8")
    copied = (target / "metrics" / "cycles.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line) for line in copied] == [
        {"signal": "HOLD"},
        {"signal": "BUY", "news": {"query": "btc"}},
    ]
    assert LedgerSnapshot(source, target).verify() == []


def test_snapshot_refuses_a_broken_journal_before_creating_the_target(tmp_path: Path) -> None:
    source = build_ledger(tmp_path)
    (source / "metrics" / "cycles.jsonl").write_text(
        '{"signal": "HOLD"}\nnot json\n', encoding="utf-8"
    )
    target = tmp_path / "snapshot"

    with pytest.raises(ValueError, match="line 2"):
        LedgerSnapshot(source, target).write()

    assert not target.exists()


def test_main_verify_exit_codes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    source = build_ledger(tmp_path)
    target = tmp_path / "snapshot"
    assert main(["--source", str(source), "--target", str(target)]) == 0
    assert main(["--source", str(source), "--verify", str(target)]) == 0

    (target / "api_costs.json").write_text("{}", encoding="utf-8")

    assert main(["--source", str(source), "--verify", str(target)]) == 1
    assert "1 problem(s)" in capsys.readouterr().out


def test_default_snapshot_copies_the_global_cost_account(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "data"
    registry = MarketRegistry(root, "spot", False)
    specs = (
        MarketSpec("BTC/USDC", "4h", "binance", "default"),
        MarketSpec("ETH/USDC", "1h", "binance", "default"),
    )
    registry.record_active(list(specs))
    trading = registry.market_dir(registry.market_id(specs[1])) / "trading"
    (trading / "metrics").mkdir(parents=True)
    (trading / "statistics.json").write_text(json.dumps({"total_trades": 1}), encoding="utf-8")
    (trading / "metrics" / "cycles.jsonl").write_text('{"signal": "HOLD"}\n', encoding="utf-8")
    with sqlite3.connect(trading / "trade_history.db") as connection:
        connection.execute("CREATE TABLE trade_history (id INTEGER PRIMARY KEY, action TEXT)")
        connection.execute("INSERT INTO trade_history (action) VALUES ('HOLD')")
    global_costs = root / "trading" / "api_costs.json"
    global_costs.parent.mkdir(parents=True)
    global_costs.write_text(json.dumps({"deepseek": {"total_cost": 2.5}}), encoding="utf-8")
    monkeypatch.setattr(market_paths, "DATA_ROOT", root)
    target = tmp_path / "snapshot"

    assert main(["--market", "eth/usdc 1h", "--target", str(target)]) == 0
    assert main(["--verify", str(target)]) == 0

    copied = json.loads((target / "api_costs.json").read_text(encoding="utf-8"))
    assert copied == {"deepseek": {"total_cost": 2.5}}


def test_a_market_snapshot_records_which_market_it_froze(tmp_path: Path) -> None:
    spec = MarketSpec("ETH/USDC", "1h", "binance", "default")
    registry = MarketRegistry(tmp_path / "data", "spot", False)
    registry.record_active([spec])
    market_dir = registry.market_dir(registry.market_id(spec))
    source = build_ledger(market_dir)
    target = tmp_path / "elsewhere" / "2026-12-18"

    manifest = LedgerSnapshot(source, target).write()

    assert manifest["market"] == {"market_id": registry.market_id(spec), "pair": "ETH/USDC", "timeframe": "1h"}
    assert market_paths.MarketPaths.identity(target) == manifest["market"]
    assert LedgerSnapshot(source, target).verify() == []
