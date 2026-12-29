from __future__ import annotations

import json
import math
import sqlite3
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.trading.data_models import ENTRY_SIGNALS
from src.trading.entry_ev import EntryEVGate
from src.trading.guards.transitional_di import TransitionalDiGuard
from src.trading.statistics_calculator import StatisticsCalculator

PROFILES = ("classic", "minimal")
PAIR = "BTC/USDC"
TIMEFRAME = "4h"
EXCHANGE = "binance"
UNKNOWN = None


@dataclass(frozen=True, slots=True)
class ClosedEntry:
    action: str
    net_quote: float
    indicators: dict[str, Any]


@dataclass(frozen=True, slots=True)
class FilterSummary:
    evaluated: int
    blocked: int
    unknown: int
    baseline: float
    filtered: float

    @property
    def delta(self) -> float:
        return self.filtered - self.baseline


class GateComparisonReport:
    def __init__(self, data_root: Path | None = None) -> None:
        self.data_root = (data_root or REPO_ROOT / "data").resolve()

    @staticmethod
    def _number(value: Any) -> float | None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        number = float(value)
        return number if math.isfinite(number) else None

    @staticmethod
    def ev_would_block(entry: ClosedEntry) -> bool | None:
        margin_pp = GateComparisonReport._number(entry.indicators.get("margin_pp"))
        if margin_pp is None:
            return UNKNOWN
        return margin_pp + 1e-9 < EntryEVGate.PAPER_MIN_MARGIN_PP

    @staticmethod
    def transitional_di_would_block(entry: ClosedEntry) -> bool | None:
        inputs = entry.indicators.get("transitional_di_inputs")
        if not isinstance(inputs, dict):
            return UNKNOWN
        values = [
            GateComparisonReport._number(inputs.get(key))
            for key in ("choppiness", "adx", "plus_di", "minus_di", "adx_strong_threshold")
        ]
        if any(value is None for value in values):
            return UNKNOWN
        choppiness, adx, plus_di, minus_di, threshold = values
        conditions = SimpleNamespace(
            choppiness=choppiness, adx=adx, plus_di=plus_di, minus_di=minus_di,
        )
        intent = SimpleNamespace(signal=entry.action, market_conditions=conditions)
        config = SimpleNamespace(PAPER_MODE=True, STRATEGY_PROFILE="default")
        result = TransitionalDiGuard(
            lambda: {"adx_strong_threshold": threshold},
        ).check(intent, capital=0.0, config=config)
        return not result.passed

    @staticmethod
    def nearest_tp_would_block(entry: ClosedEntry) -> bool | None:
        check = entry.indicators.get("nearest_level_check")
        if not isinstance(check, dict):
            return UNKNOWN
        mismatches = check.get("mismatches")
        if not isinstance(mismatches, list):
            return UNKNOWN
        return any(
            isinstance(mismatch, dict) and mismatch.get("origin") == "analysis"
            for mismatch in mismatches
        )

    @staticmethod
    def summarize(
        entries: list[ClosedEntry],
        gate: Callable[[ClosedEntry], bool | None],
    ) -> FilterSummary:
        evaluated = blocked = unknown = 0
        baseline = filtered = 0.0
        for entry in entries:
            verdict = gate(entry)
            if verdict is UNKNOWN:
                unknown += 1
                continue
            evaluated += 1
            baseline += entry.net_quote
            if verdict:
                blocked += 1
            else:
                filtered += entry.net_quote
        return FilterSummary(evaluated, blocked, unknown, baseline, filtered)

    @staticmethod
    def _decode_json(raw: Any) -> Any:
        if isinstance(raw, str):
            try:
                return json.loads(raw)
            except ValueError:
                return None
        return raw

    def _profile_market_dirs(self, profile: str) -> list[Path]:
        index_path = self.data_root / "markets" / "index.json"
        if not index_path.exists():
            return []
        try:
            index = json.loads(index_path.read_text(encoding="utf-8"))
        except ValueError:
            return []
        markets = index.get("markets") if isinstance(index, dict) else None
        active = index.get("active") if isinstance(index, dict) else None
        if not isinstance(markets, dict) or not isinstance(active, list):
            return []
        active_ids = {str(market_id) for market_id in active}
        directories = []
        for market_id, meta in markets.items():
            if market_id not in active_ids or not isinstance(meta, dict):
                continue
            if (
                meta.get("exchange") == EXCHANGE
                and meta.get("pair") == PAIR
                and meta.get("timeframe") == TIMEFRAME
                and meta.get("strategy_profile") == profile
            ):
                directories.append(self.data_root / "markets" / market_id)
        return sorted(directories)

    def _closed_entries(self, market_dir: Path) -> list[ClosedEntry]:
        database = market_dir / "trading" / "trade_history.db"
        if not database.exists():
            return []
        connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
        connection.row_factory = sqlite3.Row
        try:
            rows = [dict(row) for row in connection.execute(
                "SELECT * FROM trade_history ORDER BY timestamp ASC"
            )]
        finally:
            connection.close()
        for row in rows:
            row["indicators_json"] = self._decode_json(row.get("indicators_json"))
        entries_by_timestamp: dict[str, dict[str, Any]] = {}
        for row in rows:
            if str(row.get("action") or "").upper() in ENTRY_SIGNALS:
                entries_by_timestamp.setdefault(str(row.get("timestamp") or ""), row)
        closed = []
        for trade in StatisticsCalculator.scan_closed_trades(rows).trades:
            entry_row = entries_by_timestamp.get(trade.entry_time or "")
            indicators = entry_row.get("indicators_json") if entry_row else {}
            if not isinstance(indicators, dict):
                indicators = {}
            action = (
                str(entry_row.get("action") or "").upper()
                if entry_row is not None
                else ("BUY" if trade.direction == "LONG" else "SELL")
            )
            closed.append(ClosedEntry(action, float(trade.pnl_quote), indicators))
        return closed

    def _profile_entries(self, profile: str) -> tuple[list[Path], list[ClosedEntry]]:
        directories = self._profile_market_dirs(profile)
        entries: list[ClosedEntry] = []
        for directory in directories:
            entries.extend(self._closed_entries(directory))
        return directories, entries

    @staticmethod
    def _money(value: float) -> str:
        return f"${value:+.2f}"

    def _render_profile(self, profile: str) -> str:
        directories, entries = self._profile_entries(profile)
        lines = [f"## {profile}", ""]
        if directories:
            market_ids = ", ".join(f"`{directory.name}`" for directory in directories)
            lines.append(f"Rynki: {market_ids}")
        else:
            lines.append("Brak rynku BTC/USDC 4h dla tego profilu w `data/markets/index.json`.")
        lines.append(f"Zamknięte wejścia: {len(entries)}")
        lines.append("")
        lines.append("| Filtr | Ocenione | Zablokowane | Nieznane | Netto bez filtra | Netto z filtrem | Różnica netto |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        rows = (
            ("EV", self.ev_would_block),
            ("Transitional DI", self.transitional_di_would_block),
            ("nearest TP", self.nearest_tp_would_block),
        )
        for label, gate in rows:
            summary = self.summarize(entries, gate)
            if summary.evaluated == 0:
                numbers = "brak danych | brak danych | brak danych"
            else:
                numbers = (
                    f"{self._money(summary.baseline)} | {self._money(summary.filtered)} | "
                    f"{self._money(summary.delta)}"
                )
            lines.append(
                f"| {label} | {summary.evaluated} | {summary.blocked} | {summary.unknown} | {numbers} |"
            )
        return "\n".join(lines)

    def render(self) -> str:
        parts = [
            "# Porównanie filtrów wejścia BTC/USDC 4h (paper)",
            "",
            (
                "Rzeczywiste zamknięte wejścia profili `classic` i `minimal`, osobno. Dla każdej "
                "transakcji wynik netto po kosztach jest ten sam; filtr, który zablokowałby wejście, "
                "liczy 0. Wejścia bez wymaganej telemetrii są liczone jako nieznane i wyłączone "
                "z porównania netto."
            ),
        ]
        for profile in PROFILES:
            parts.append("")
            parts.append(self._render_profile(profile))
        return "\n".join(parts) + "\n"


def main() -> None:
    print(GateComparisonReport().render(), end="")


if __name__ == "__main__":
    main()
