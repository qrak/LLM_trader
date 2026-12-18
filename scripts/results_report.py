from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.ledger_facts import (
    benchmark,
    ledger_costs,
    ledger_facts,
    load_cycles,
    load_json,
    load_period,
    load_trades,
    net_after_inference,
)
from scripts.market_paths import MarketPaths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Print the paper-trading ledger, inference cost and the buy-and-hold benchmark.")
    parser.add_argument("--data-dir", default=None, type=Path)
    parser.add_argument("--market", default=None, help="market id prefix or label; default: the only active market")
    parser.add_argument("--symbol", default="BTCUSDC")
    parser.add_argument(
        "--json",
        default=None,
        metavar="PATH",
        help="write the same numbers as JSON to PATH, or to stdout with '-'",
    )
    args = parser.parse_args(argv)
    if args.data_dir is not None and args.market is not None:
        parser.error("--data-dir cannot be combined with --market")
    if args.data_dir is not None:
        data_dir = args.data_dir
    else:
        try:
            data_dir = MarketPaths.trading_dir(args.market)
        except LookupError as error:
            MarketPaths.report_lookup_error(error)
            return 2

    if args.json:
        payload = ledger_facts(data_dir, args.symbol)
        stats = load_json(data_dir / "statistics.json")
        payload["winners"] = stats.get("winning_trades")
        payload["losers"] = stats.get("losing_trades")
        payload["trades"] = load_trades(data_dir)
        text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
        if args.json == "-":
            print(text, end="")
        else:
            Path(args.json).write_text(text, encoding="utf-8")
        return 0

    stats = load_json(data_dir / "statistics.json")
    market = MarketPaths.identity(data_dir)
    costs = ledger_costs(data_dir, market)
    trades = load_trades(data_dir)
    cycles = load_cycles(data_dir)

    label = f"{market.get('pair')} {market.get('timeframe')}" if market else "unknown market"
    print(f"Market: {label}\n")
    print("## Ledger\n")
    print("| metric | value |")
    print("|---|---|")
    for key, label in [
        ("total_trades", "Closed trades"),
        ("winning_trades", "Winners"),
        ("losing_trades", "Losers"),
        ("win_rate", "Win rate %"),
        ("total_pnl_pct", "P&L %"),
        ("total_pnl_quote", "P&L USD"),
        ("profit_factor", "Profit factor"),
        ("sharpe_ratio", "Sharpe"),
        ("sortino_ratio", "Sortino"),
        ("max_drawdown_pct", "Max drawdown %"),
        ("best_trade_pct", "Best trade %"),
        ("worst_trade_pct", "Worst trade %"),
    ]:
        if key in stats:
            value = stats[key]
            if isinstance(value, float):
                value = round(value, 2)
            print(f"| {label} | {value} |")
    if stats.get("last_updated"):
        print(f"\nLedger written at `{stats['last_updated']}`.\n")

    print("## Inference cost\n")
    print("| item | value |")
    print("|---|---|")
    scope = "this market's measured cycles" if costs["scope"] == "market" else "the whole cost account"
    print(f"| Scope | {scope} |")
    print(f"| Total USD | {costs.get('total', 0)} |")
    if costs["coverage"] is not None:
        print(f"| Cycles with a measured cost | {costs['coverage']:.1%} |")
    for provider, amount in costs.get("providers", {}).items():
        print(f"| {provider} | {amount} |")
    print(f"| Input tokens | {costs.get('tokens_in', 0):,} |")
    print(f"| Output tokens | {costs.get('tokens_out', 0):,} |")
    if stats.get("total_pnl_quote") is not None:
        net = net_after_inference(stats["total_pnl_quote"], costs)
        print(f"| Net after inference | {'unavailable (cost not measured for every cycle)' if net is None else net} |")
    print()

    if cycles:
        print("## Analysis cycles\n")
        print(f"- cycles: {cycles['count']}")
        print(f"- median latency: {cycles['latency_median']} s")
        print(f"- mean inference cost: ${cycles['avg_cost']}")
        print(f"- signals: {cycles['signals']}\n")

    print("## Closed trades\n")
    print("| closed | direction | P&L % | close reason |")
    print("|---|---|---|---|")
    for trade in trades:
        pnl = "-" if trade["pnl_pct"] is None else f"{trade['pnl_pct']:.2f}"
        print(f"| {trade['when']} | {trade['direction']} | {pnl} | {trade['reason']} |")
    print()

    first, last = load_period(data_dir)
    if first and last:
        start = datetime.fromisoformat(first).replace(tzinfo=timezone.utc)
        end = datetime.fromisoformat(last).replace(tzinfo=timezone.utc)
        bench = benchmark(args.symbol, start, end)
        print("## Buy-and-hold benchmark\n")
        if "error" in bench:
            print(f"unavailable: {bench['error']}")
        else:
            print(f"- {bench['symbol']}, {first} to {last}: {bench['change_pct']}%")
            print(f"- {bench['start']:.2f} -> {bench['end']:.2f} over {bench['bars']} 4h bars")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
