from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from scripts.ledger_facts import ledger_facts, load_costs, load_trades
from src.config.markets import MarketSpec
from src.utils.market_registry import MarketRegistry


def frozen_ledger(tmp_path: Path) -> Path:
    data = tmp_path / "results" / "2026-11-12"
    data.mkdir(parents=True)
    (data / "statistics.json").write_text(json.dumps({"winning_trades": 6, "losing_trades": 8}), encoding="utf-8")
    connection = sqlite3.connect(data / "trade_history.db")
    connection.execute("create table trade_history (timestamp text)")
    connection.execute("insert into trade_history values ('2026-09-20T00:00:00+00:00')")
    connection.execute("insert into trade_history values ('2026-11-10T00:00:00+00:00')")
    connection.execute(
        "create table trade_post_mortem (trade_id integer, created_at text, direction text, pnl_pct real,"
        " close_reason text)"
    )
    connection.commit()
    connection.close()
    return data


def test_a_frozen_snapshot_keeps_its_own_date(tmp_path: Path) -> None:
    facts = ledger_facts(frozen_ledger(tmp_path), with_benchmark=False, snapshot_at="2026-11-12")

    assert facts["snapshot_at"] == "2026-11-12"
    assert facts["window_start"] == "2026-09-20"
    assert facts["window_end"] == "2026-11-10"


def test_a_ledger_measured_now_is_stamped_today(tmp_path: Path) -> None:
    facts = ledger_facts(frozen_ledger(tmp_path), with_benchmark=False)

    assert facts["snapshot_at"] == datetime.now(timezone.utc).date().isoformat()


def ledger_with_dropped_pairs(tmp_path: Path) -> Path:
    data = tmp_path / "results" / "2026-11-12"
    data.mkdir(parents=True)
    (data / "statistics.json").write_text(
        json.dumps({"total_trades": 1, "winning_trades": 1, "losing_trades": 0}), encoding="utf-8"
    )
    connection = sqlite3.connect(data / "trade_history.db")
    connection.execute(
        "create table trade_history (id integer primary key, timestamp text, action text, price real,"
        " quantity real, quote_amount real, reasoning text, execution_quality text)"
    )
    connection.executemany(
        "insert into trade_history (timestamp, action, price, quantity, quote_amount, reasoning,"
        " execution_quality) values (?, ?, ?, ?, ?, ?, ?)",
        [
            ("2026-09-20T00:00:00+00:00", "BUY", 100.0, 1.0, 100.0, "entry", None),
            ("2026-09-20T04:00:00+00:00", "CLOSE", 110.0, 1.0, 100.0, "Position closed: take_profit.", None),
            ("2026-09-21T00:00:00+00:00", "BUY", 100.0, 1.0, 100.0, "entry", None),
            ("2026-09-21T04:00:00+00:00", "CLOSE", 105.0, 1.0, 100.0, "EXIT FILL DIVERGENCE: diverged.",
             '{"eligible": false}'),
            ("2026-09-22T00:00:00+00:00", "BUY", 100.0, 1.0, 100.0, "entry", None),
            ("2026-09-22T04:00:00+00:00", "CLOSE", 100.0, 1.0, 100.0, "Position closed: blocked.",
             '{"eligible": false}'),
        ],
    )
    connection.execute(
        "create table trade_post_mortem (trade_id integer, created_at text, direction text, pnl_pct real,"
        " close_reason text)"
    )
    connection.commit()
    connection.close()
    return data


def test_a_trade_is_dated_by_its_close_not_its_post_mortem(tmp_path: Path) -> None:
    data = ledger_with_dropped_pairs(tmp_path)
    connection = sqlite3.connect(data / "trade_history.db")
    connection.execute(
        "insert into trade_post_mortem values (2, '2026-09-21 01:00:00', 'LONG', 10.0,"
        " 'take_profit at 110 — RECONSTRUCTED')"
    )
    connection.commit()
    connection.close()

    assert load_trades(data) == [
        {"when": "2026-09-20", "direction": "LONG", "pnl_pct": 10.0, "reason": "take profit"}
    ]


def test_excluded_trades_counts_the_pairs_the_statistics_dropped(tmp_path: Path) -> None:
    facts = ledger_facts(ledger_with_dropped_pairs(tmp_path), with_benchmark=False, snapshot_at="2026-11-12")

    assert facts["closed_trades"] == 1
    assert facts["counted_trades"] == 1
    assert facts["excluded_trades"] == 2


def test_live_market_costs_come_once_from_the_global_account(tmp_path: Path) -> None:
    trading = tmp_path / "data" / "markets" / ("a" * 64) / "trading"
    trading.mkdir(parents=True)
    global_costs = tmp_path / "data" / "trading" / "api_costs.json"
    global_costs.parent.mkdir(parents=True)
    global_costs.write_text(
        json.dumps({"deepseek": {"total_cost": 3.0, "total_input_tokens": 10, "total_output_tokens": 5}}),
        encoding="utf-8",
    )

    assert load_costs(trading)["total"] == 3.0

    (trading / "api_costs.json").write_text(json.dumps({"deepseek": {"total_cost": 1.0}}), encoding="utf-8")

    assert load_costs(trading)["total"] == 1.0


def market_ledger(tmp_path: Path, spec: MarketSpec, cycles: list[dict], pnl: float = 20.0) -> Path:
    registry = MarketRegistry(tmp_path / "data", "spot", False)
    registry.record_active([spec])
    trading = registry.market_dir(registry.market_id(spec)) / "trading"
    (trading / "metrics").mkdir(parents=True)
    (trading / "statistics.json").write_text(
        json.dumps({"total_trades": 1, "winning_trades": 1, "losing_trades": 0, "total_pnl_quote": pnl}),
        encoding="utf-8",
    )
    (trading / "metrics" / "cycles.jsonl").write_text(
        "".join(json.dumps(cycle) + "\n" for cycle in cycles), encoding="utf-8"
    )
    connection = sqlite3.connect(trading / "trade_history.db")
    connection.execute("create table trade_history (timestamp text)")
    connection.execute("insert into trade_history values ('2026-12-01T00:00:00+00:00')")
    connection.commit()
    connection.close()
    global_costs = tmp_path / "data" / "trading" / "api_costs.json"
    global_costs.parent.mkdir(parents=True, exist_ok=True)
    global_costs.write_text(json.dumps({"deepseek": {"total_cost": 7.0}}), encoding="utf-8")
    return trading


def test_a_market_ledger_names_its_own_pair_and_books_only_its_own_measured_cost(tmp_path: Path) -> None:
    eth = market_ledger(
        tmp_path,
        MarketSpec("ETH/USDC", "1h", "binance", "default"),
        [{"inference_cost_usd": 0.5, "prompt_tokens": 100, "completion_tokens": 10},
         {"inference_cost_usd": 0.0, "prompt_tokens": 50, "completion_tokens": 5}],
    )

    facts = ledger_facts(eth, symbol="BTCUSDC", with_benchmark=False)

    assert (facts["pair"], facts["timeframe"]) == ("ETH/USDC", "1h")
    assert facts["inference_usd"] == 0.5
    assert (facts["tokens_in"], facts["tokens_out"]) == (150, 15)
    assert facts["inference_scope"] == "market"
    assert facts["net_after_inference_usd"] == 19.5


def test_a_market_with_an_unmeasured_cycle_has_no_net_result(tmp_path: Path) -> None:
    btc = market_ledger(
        tmp_path,
        MarketSpec("BTC/USDC", "4h", "binance", "default"),
        [{"inference_cost_usd": 0.5}, {"signal": "HOLD"}],
    )

    facts = ledger_facts(btc, with_benchmark=False)

    assert facts["inference_coverage"] == 0.5
    assert facts["net_after_inference_usd"] is None


def test_one_unmeasured_cycle_in_many_still_withholds_the_net(tmp_path: Path) -> None:
    cycles = [{"inference_cost_usd": 0.001}] * 19_999 + [{"signal": "HOLD"}]
    btc = market_ledger(tmp_path, MarketSpec("BTC/USDC", "4h", "binance", "default"), cycles)

    facts = ledger_facts(btc, with_benchmark=False)

    assert facts["inference_coverage"] == 1.0
    assert facts["net_after_inference_usd"] is None


def test_an_unidentified_directory_is_not_labelled_btc(tmp_path: Path) -> None:
    facts = ledger_facts(frozen_ledger(tmp_path), with_benchmark=False, snapshot_at="2026-11-12")

    assert (facts["pair"], facts["timeframe"]) == (None, None)
