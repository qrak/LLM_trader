

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.market_paths import MarketPaths


def _check_db(db_path: Path) -> None:
    if not db_path.exists():
        print(f"Error: Database not found at {db_path}")
        print("Run the bot at least once to create the SQLite trade history database.")
        sys.exit(1)


def _format_trade(row: dict) -> str:

    ts = row.get("timestamp", "?")[:19]
    sym = row.get("symbol", "?")
    act = row.get("action", "?")
    price = row.get("price")
    size = row.get("position_size")
    fee = row.get("fee")
    conf = row.get("confidence", "?")
    reason = (row.get("reasoning") or "")[:120]

    line = f"[{ts}] {act:12s} {sym:10s}"
    if price:
        line += f" @ ${price:,.2f}"
    if size:
        line += f"  size={size*100:.1f}%"
    if fee:
        line += f"  fee=${fee:.4f}"
    line += f"  conf={conf}"
    if reason:
        line += f"\n    → {reason}"
    return line


def cmd_recent(args: argparse.Namespace, db_path: Path) -> None:

    import sqlite3
    _check_db(db_path)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row

    limit = args.limit or 20
    order = "ASC" if (getattr(args, "order", None) or "").upper() == "ASC" else "DESC"

    sql = f"SELECT * FROM trade_history ORDER BY timestamp {order} LIMIT ?"
    rows = conn.execute(sql, [limit]).fetchall()
    conn.close()

    if not rows:
        print("No trades found.")
        return

    print(f"\n=== Last {len(rows)} trades ===\n")
    for row in rows:
        print(_format_trade(dict(row)))
    print()


def cmd_search(args: argparse.Namespace, db_path: Path) -> None:

    import sqlite3
    _check_db(db_path)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row

    conditions = []
    params = []

    if args.symbol:
        conditions.append("symbol = ?")
        params.append(args.symbol)
    if args.action:
        conditions.append("action = ?")
        params.append(args.action)
    if args.since:
        conditions.append("timestamp >= ?")
        params.append(args.since)
    if args.until:
        conditions.append("timestamp <= ?")
        params.append(args.until)

    where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
    order = "ASC" if (getattr(args, "order", None) or "").upper() == "ASC" else "DESC"
    limit = args.limit or 20
    offset = args.offset or 0

    sql = f"SELECT * FROM trade_history {where} ORDER BY timestamp {order} LIMIT ? OFFSET ?"
    params.extend([limit, offset])

    rows = conn.execute(sql, params).fetchall()
    count_sql = f"SELECT COUNT(*) FROM trade_history {where}"
    total = conn.execute(count_sql, params[:-2] if conditions else []).fetchone()[0]
    conn.close()

    if not rows:
        print("No trades match the filter criteria.")
        return

    print(f"\n=== {len(rows)} of {total} matching trades ===\n")
    for row in rows:
        print(_format_trade(dict(row)))
    print()


def cmd_stats(_args: argparse.Namespace, db_path: Path) -> None:

    import sqlite3
    _check_db(db_path)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row

    total = conn.execute("SELECT COUNT(*) as cnt FROM trade_history").fetchone()["cnt"]
    first = conn.execute("SELECT MIN(timestamp) as ts FROM trade_history").fetchone()["ts"]
    last = conn.execute("SELECT MAX(timestamp) as ts FROM trade_history").fetchone()["ts"]

    by_action = conn.execute(
        "SELECT action, COUNT(*) as cnt FROM trade_history GROUP BY action ORDER BY cnt DESC"
    ).fetchall()

    by_symbol = conn.execute(
        "SELECT symbol, COUNT(*) as cnt FROM trade_history GROUP BY symbol ORDER BY cnt DESC"
    ).fetchall()

    entry_count = conn.execute(
        "SELECT COUNT(*) as cnt FROM trade_history WHERE action IN ('BUY', 'SELL')"
    ).fetchone()["cnt"]
    close_count = conn.execute(
        "SELECT COUNT(*) as cnt FROM trade_history WHERE action LIKE 'CLOSE%'"
    ).fetchone()["cnt"]

    conn.close()

    print("\n=== Trade History Statistics ===\n")
    print(f"  Total records:   {total}")
    print(f"  Entry trades:    {entry_count} (BUY/SELL)")
    print(f"  Close events:    {close_count}")
    print(f"  Date range:      {first[:10] if first else 'N/A'} → {last[:10] if last else 'N/A'}")
    print()

    print("  By action:")
    for row in by_action:
        print(f"    {row['action']:20s}  {row['cnt']:>6d}")
    print()

    print("  By symbol:")
    for row in by_symbol:
        print(f"    {row['symbol']:10s}  {row['cnt']:>6d}")
    print()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Query the LLM_trader trade history SQLite database.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Read-only queries against the SQLite trade history written by the bot.",
    )
    sub = parser.add_subparsers(dest="command", help="Command to run")

    p_recent = sub.add_parser("recent", help="Show recent trades")
    p_recent.add_argument("--market", default=None)
    p_recent.add_argument("--limit", type=int)
    p_recent.add_argument("--order", choices=["DESC", "ASC"])

    p_search = sub.add_parser("search", help="Search trades")
    p_search.add_argument("--market", default=None)
    p_search.add_argument("--symbol")
    p_search.add_argument("--action")
    p_search.add_argument("--since")
    p_search.add_argument("--until")
    p_search.add_argument("--limit", type=int)
    p_search.add_argument("--offset", type=int)
    p_search.add_argument("--order", choices=["DESC", "ASC"])

    p_stats = sub.add_parser("stats", help="Show aggregate statistics")
    p_stats.add_argument("--market", default=None)

    args = parser.parse_args(argv)

    if args.command not in ("recent", "search", "stats"):
        parser.print_help()
        return 1
    try:
        db_path = MarketPaths.trading_dir(args.market) / "trade_history.db"
    except LookupError as error:
        MarketPaths.report_lookup_error(error)
        return 2
    if args.command == "recent":
        cmd_recent(args, db_path)
    elif args.command == "search":
        cmd_search(args, db_path)
    else:
        cmd_stats(args, db_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
