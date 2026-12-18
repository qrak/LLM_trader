

from __future__ import annotations

import argparse
import logging
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.market_paths import MarketLocation, MarketPaths
from src.config.loader import config
from src.dashboard.decision_presenter import (
    build_current_market_context,
    extract_current_atr_percentage,
)
from src.trading.brain_store_reader import BrainStoreReader
from src.trading.vector_memory_context import VectorMemoryContextMixin

LABEL_CONDITIONS = (
    ("direction", "direction"),
    ("regime", "market_regime"),
)


def win_rate(bucket: list[dict[str, Any]]) -> tuple[int, int, float]:

    wins = sum(1 for meta in bucket if meta.get("outcome") == "WIN")
    return wins, len(bucket), (100.0 * wins / len(bucket)) if bucket else 0.0


def label_rows(experiences: list[dict[str, Any]], min_n: int) -> list[str]:

    lines = []
    for name, key in LABEL_CONDITIONS:
        buckets: dict[str, list[dict[str, Any]]] = {}
        for meta in experiences:
            label = meta.get(key)
            if label not in (None, ""):
                buckets.setdefault(str(label), []).append(meta)
        usable = {label: bucket for label, bucket in buckets.items() if len(bucket) >= min_n}
        if len(usable) < 2:
            lines.append(f"{name:<14} not enough bucketed trades (needs two buckets with n >= {min_n})")
            continue
        rates = {label: win_rate(bucket) for label, bucket in usable.items()}
        spread = max(rate for _, _, rate in rates.values()) - min(rate for _, _, rate in rates.values())
        detail = "  ".join(
            f"{label}:{rate:.0f}%/{n}"
            for label, (_, n, rate) in sorted(rates.items(), key=lambda item: -item[1][2])
        )
        lines.append(f"{name:<14} spread {spread:4.0f} pp   {detail}")
    return lines


def match_rows(
    experiences: list[dict[str, Any]],
    query_document: str,
    current_atr_percentage: float | None,
    min_n: int,
) -> list[str]:

    match: dict[str, list[dict[str, Any]]] = {}
    differs: dict[str, list[dict[str, Any]]] = {}
    for meta in experiences:
        checks = VectorMemoryContextMixin.condition_checks(meta, query_document, current_atr_percentage)
        for condition, matched in checks.items():
            (match if matched else differs).setdefault(condition, []).append(meta)
    lines = []
    for condition in sorted(set(match) | set(differs)):
        _, n_match, rate_match = win_rate(match.get(condition, []))
        _, n_differs, rate_differs = win_rate(differs.get(condition, []))
        cells = f"match {rate_match:3.0f}%/{n_match:<3} differs {rate_differs:3.0f}%/{n_differs:<3}"
        if min(n_match, n_differs) < min_n:
            lines.append(f"{condition:<14} {cells} (a side has n < {min_n})")
            continue
        lines.append(f"{condition:<14} {cells} spread {abs(rate_match - rate_differs):4.0f} pp")
    return lines or ["no condition is comparable between the stored trades and the current market"]


def report(
    experiences: list[dict[str, Any]],
    query_document: str,
    current_atr_percentage: float | None,
    min_n: int,
) -> str:

    wins, total, baseline = win_rate(experiences)
    lines = [
        f"closed trades: {total}  baseline win rate: {baseline:.1f}% ({wins}W)",
        *label_rows(experiences, min_n),
        f"current market: {query_document}",
        *match_rows(experiences, query_document, current_atr_percentage, min_n),
    ]
    return "\n".join(lines)


def current_market(location: MarketLocation) -> tuple[str, float | None]:

    bound = config.for_market(location.spec, data_dir=str(location.market_dir))
    _, query_document = build_current_market_context(bound, logging.getLogger("brain_condition_stats"))
    return query_document, extract_current_atr_percentage(bound)


def main(argv: list[str] | None = None) -> int:

    parser = argparse.ArgumentParser(
        description="Per-condition win rates over stored closed trades, split by the prompt's condition match"
    )
    parser.add_argument("--market", default=None, help="market id prefix or label; default: the only active market")
    parser.add_argument("--brain", default="", help="brain directory (default: newest under the market's trading dir)")
    parser.add_argument("--min-n", type=int, default=3, help="minimum trades per bucket")
    parser.add_argument("--context", default="", help="query document to compare against (default: last decision)")
    parser.add_argument("--atr-pct", type=float, default=None, help="current ATR%% when --context is given")
    args = parser.parse_args(argv)

    try:
        location = MarketPaths.locate(args.market)
    except LookupError as error:
        MarketPaths.report_lookup_error(error)
        return 2
    root = location.trading_dir
    reader = BrainStoreReader(args.brain) if args.brain else BrainStoreReader.latest(root)
    if reader is None or not reader.database.is_file():
        print(f"no brain store under {root}", file=sys.stderr)
        return 1
    experiences = reader.experiences()
    if not experiences:
        print(f"no closed trades in {reader.database}", file=sys.stderr)
        return 1
    query_document, atr_pct = (args.context, args.atr_pct) if args.context else current_market(location)
    if not query_document:
        print("no current market context: pass --context or run one analysis first", file=sys.stderr)
        return 1
    print(report(experiences, query_document, atr_pct, args.min_n))
    outcomes = Counter(str(meta.get("outcome")) for meta in experiences)
    print(f"outcomes: {dict(outcomes)}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
