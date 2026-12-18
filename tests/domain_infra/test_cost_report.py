

import json

from scripts import market_paths
from scripts.cost_report import build_report, main
from src.config.markets import MarketSpec
from src.utils.market_registry import MarketRegistry


def write_journal(data_dir, records):

    metrics_dir = data_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(record) for record in records]
    (metrics_dir / "cycles.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_build_report_separates_gross_and_net(tmp_path):
    write_journal(
        tmp_path,
        [
            {"inference_cost_usd": 0.10},
            {"inference_cost_usd": 0.0},
            {"inference_cost_usd": None},
            {"inference_cost_usd": float("nan")},
            {"inference_cost_usd": float("inf")},
        ],
    )
    (tmp_path / "statistics.json").write_text(
        json.dumps({"total_pnl_quote": 5.0, "total_trades": 10}),
        encoding="utf-8",
    )

    report = build_report(tmp_path)

    assert report is not None
    assert report["cycles"] == 5
    assert report["analyses_with_cost"] == 2
    assert report["inference_total"] == 0.10
    assert report["gross_pnl"] == 5.0
    assert report["net_pnl"] == 4.9
    assert report["cost_per_analysis"] == 0.05
    assert report["cost_per_closed_trade"] == 0.01
    assert report["coverage"] == 0.4


def test_build_report_without_statistics_still_reports_cost(tmp_path):
    write_journal(tmp_path, [{"inference_cost_usd": 0.25}])

    report = build_report(tmp_path)

    assert report is not None
    assert report["inference_total"] == 0.25
    assert report["gross_pnl"] is None
    assert report["net_pnl"] is None
    assert report["statistics_available"] is False


def test_main_exits_one_without_a_journal(tmp_path, capsys):
    assert main(["--data-dir", str(tmp_path)]) == 1
    assert "No cycle metrics found" in capsys.readouterr().out


def test_main_prints_gross_and_net_with_data(tmp_path, capsys):
    write_journal(tmp_path, [{"inference_cost_usd": 0.25}])
    (tmp_path / "statistics.json").write_text(
        json.dumps({"total_pnl_quote": -1.0, "total_trades": 2}),
        encoding="utf-8",
    )

    assert main(["--data-dir", str(tmp_path)]) == 0

    output = capsys.readouterr().out
    assert "Gross P&L: $-1.00" in output
    assert "Net P&L: $-1.25" in output
    assert "net = gross P&L" in output


def seed_two_markets(tmp_path):
    root = tmp_path / "data"
    registry = MarketRegistry(root, "spot", False)
    specs = (
        MarketSpec("BTC/USDC", "4h", "binance", "default"),
        MarketSpec("ETH/USDC", "1h", "binance", "default"),
    )
    registry.record_active(list(specs))
    directories = {}
    for spec in specs:
        trading = registry.market_dir(registry.market_id(spec)) / "trading"
        trading.mkdir(parents=True)
        directories[spec.pair] = trading
    return root, directories


def test_two_markets_require_market_and_select_the_matching_directory(tmp_path, monkeypatch, capsys):
    root, directories = seed_two_markets(tmp_path)
    monkeypatch.setattr(market_paths, "DATA_ROOT", root)
    write_journal(directories["BTC/USDC"], [{"inference_cost_usd": 0.25}])
    write_journal(directories["ETH/USDC"], [{"inference_cost_usd": 1.5}])

    assert main([]) == 2

    captured = capsys.readouterr()
    assert captured.out == ""
    assert "--market" in captured.err
    assert "BTC/USDC 4h" in captured.err and "ETH/USDC 1h" in captured.err

    assert main(["--market", "eth/usdc 1h"]) == 0

    output = capsys.readouterr().out
    assert str(directories["ETH/USDC"]) in output
    assert "$1.500000" in output
