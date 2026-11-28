

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.trading.brain_store_reader import BrainStoreReader
from src.utils.indicator_classifier import classify_adx_label, classify_rsi_label


def _chop_label(value: float) -> str:

    if value < 38:
        return "TRENDING"
    if value > 62:
        return "CHOPPY"
    return "TRANSITIONAL"


CONDITIONS = (
    ("direction", lambda meta: meta.get("direction")),
    ("regime", lambda meta: meta.get("market_regime")),
    ("adx", lambda meta: classify_adx_label(meta["adx_at_entry"]) if meta.get("adx_at_entry") is not None else None),
    ("rsi", lambda meta: classify_rsi_label(meta["rsi_at_entry"]) if meta.get("rsi_at_entry") is not None else None),
    ("volatility", lambda meta: meta.get("volatility_level")),
    ("macd", lambda meta: meta.get("macd_signal")),
    ("bb", lambda meta: meta.get("bb_pos")),
    ("volume", lambda meta: meta.get("volume_state")),
    ("supertrend", lambda meta: meta.get("supertrend_signal")),
    (
        "chop",
        lambda meta: _chop_label(meta["choppiness_at_entry"])
        if meta.get("choppiness_at_entry")
        else None,
    ),
)


def win_rate(bucket: list[dict[str, Any]]) -> tuple[int, int, float]:

    wins = sum(1 for meta in bucket if meta.get("outcome") == "WIN")
    return wins, len(bucket), (100.0 * wins / len(bucket)) if bucket else 0.0


def report(experiences: list[dict[str, Any]], min_n: int) -> str:

    wins, total, baseline = win_rate(experiences)
    lines = [f"closed trades: {total}  baseline win rate: {baseline:.1f}% ({wins}W)"]
    for name, extractor in CONDITIONS:
        buckets: dict[str, list[dict[str, Any]]] = {}
        for meta in experiences:
            try:
                label = extractor(meta)
            except (KeyError, TypeError):
                label = None
            if label in (None, ""):
                continue
            buckets.setdefault(str(label), []).append(meta)
        usable = {label: bucket for label, bucket in buckets.items() if len(bucket) >= min_n}
        if len(usable) < 2:
            lines.append(f"{name:<11} not enough bucketed trades (needs two buckets with n >= {min_n})")
            continue
        rates = {label: win_rate(bucket) for label, bucket in usable.items()}
        spread = max(rate for _, _, rate in rates.values()) - min(rate for _, _, rate in rates.values())
        detail = "  ".join(
            f"{label}:{rate:.0f}%/{n}"
            for label, (_, n, rate) in sorted(rates.items(), key=lambda item: -item[1][2])
        )
        lines.append(f"{name:<11} spread {spread:4.0f} pp   {detail}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:

    parser = argparse.ArgumentParser(description="Per-condition win rates over stored closed trades")
    parser.add_argument("--brain", default="", help="brain directory (default: newest under data/trading)")
    parser.add_argument("--min-n", type=int, default=3, help="minimum trades per bucket")
    args = parser.parse_args(argv)

    root = REPO_ROOT / "data" / "trading"
    reader = BrainStoreReader(args.brain) if args.brain else BrainStoreReader.latest(root)
    if reader is None or not reader.database.is_file():
        print(f"no brain store under {root}", file=sys.stderr)
        return 1
    experiences = reader.experiences()
    if not experiences:
        print(f"no closed trades in {reader.database}", file=sys.stderr)
        return 1
    print(report(experiences, args.min_n))
    outcomes = Counter(str(meta.get("outcome")) for meta in experiences)
    print(f"outcomes: {dict(outcomes)}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
