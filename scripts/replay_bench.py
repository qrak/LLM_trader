from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.ledger_facts import klines
from scripts.market_paths import MarketPaths
from src.config.loader import config
from src.indicators.volatility.volatility_indicators import atr_numba
from src.trading.data_models import (
    ENTRY_SIGNALS,
    EXIT_SIGNALS,
    LONG_ENTRY_SIGNALS,
    closed_trade_is_eligible,
)
from src.trading.statistics_calculator import StatisticsCalculator

BENCH_DIR = REPO_ROOT / "results" / "bench"
CANDLE_NAME = "BTCUSDC-4h.json"
BENCH_MARKET = ("BTC/USDC", "4h")
SPAN_MS = 4 * 3600 * 1000
WARMUP_BARS = 60
FEE_RATE = float(config.TRANSACTION_FEE_PERCENT)
SLIPPAGE_RATE = 0.0005
RANDOM_SEEDS = 1000
RANDOM_SEED = 20261127
DEFAULT_CAPITAL = float(config.DEMO_QUOTE_CAPITAL)
BLOCK_START = "<!-- bench:start -->"
BLOCK_END = "<!-- bench:end -->"


@dataclass(slots=True, frozen=True)
class Fill:
    trade_id: int
    side: str
    entry_ts: datetime
    exit_ts: datetime
    entry: float
    exit: float
    quantity: float
    notional: float

    def pnl_pct(self) -> float:
        move = self.exit - self.entry if self.side == "LONG" else self.entry - self.exit
        return move / self.entry * 100


@dataclass(slots=True, frozen=True)
class Trade:
    id: int
    side: str
    entry_ts: datetime
    exit_ts: datetime
    entry: float
    exit: float
    stop_loss: float | None
    take_profit: float | None
    quantity: float
    notional: float


@dataclass(slots=True)
class Position:
    side: str
    entry: float
    entry_ts: datetime
    stop: float
    quantity: float


class Candles:
    def __init__(self, rows: np.ndarray) -> None:
        self.rows = rows
        self._atr: dict[int, np.ndarray] = {}

    @classmethod
    def parse(cls, payload: list[list[float]]) -> Candles:
        return cls(np.asarray(payload, dtype=float))

    @property
    def opens_ms(self) -> np.ndarray:
        return self.rows[:, 0]

    @property
    def opens(self) -> np.ndarray:
        return self.rows[:, 1]

    @property
    def highs(self) -> np.ndarray:
        return self.rows[:, 2]

    @property
    def lows(self) -> np.ndarray:
        return self.rows[:, 3]

    @property
    def closes(self) -> np.ndarray:
        return self.rows[:, 4]

    def __len__(self) -> int:
        return int(self.rows.shape[0])

    def atr(self, length: int = 14) -> np.ndarray:
        if length not in self._atr:
            self._atr[length] = atr_numba(self.highs, self.lows, self.closes, length)
        return self._atr[length]

    def first_open_at_or_after(self, moment: datetime) -> int:
        return int(np.searchsorted(self.opens_ms, moment.timestamp() * 1000, side="left"))

    def candle_containing(self, moment: datetime) -> int:
        index = int(np.searchsorted(self.opens_ms, moment.timestamp() * 1000, side="right")) - 1
        return min(max(index, 0), len(self) - 1)

    def close_time(self, index: int) -> datetime:
        return datetime.fromtimestamp((self.opens_ms[index] + SPAN_MS) / 1000, tz=timezone.utc)

    def open_time(self, index: int) -> datetime:
        return datetime.fromtimestamp(self.opens_ms[index] / 1000, tz=timezone.utc)

    def covers(self, start: int, stop: int) -> bool:
        return start < len(self) and stop < len(self) and start <= stop

    def day_span(self, start: datetime, end: datetime) -> tuple[int, int]:
        day_start = start.replace(hour=0, minute=0, second=0, microsecond=0)
        day_stop = end.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=1)
        first = self.first_open_at_or_after(day_start)
        closes_ms = self.opens_ms + SPAN_MS
        last = int(np.searchsorted(closes_ms, day_stop.timestamp() * 1000, side="right")) - 1
        return first, min(max(last, first), len(self) - 1)


class CandleStore:
    def __init__(self, path: Path) -> None:
        self.path = path

    def sha256(self) -> str:
        return hashlib.sha256(self.path.read_bytes()).hexdigest()

    def load(self, expected: str | None) -> Candles:
        digest = self.sha256()
        if expected is not None and digest != expected:
            raise ValueError(f"{self.path}: sha256 {digest} differs from the recorded {expected}")
        return Candles.parse(json.loads(self.path.read_text(encoding="utf-8")))

    def freeze(self, symbol: str, start: datetime, end: datetime) -> dict[str, Any]:
        now_ms = datetime.now(tz=timezone.utc).timestamp() * 1000
        end_ms = end.timestamp() * 1000
        bars = [bar for bar in klines(symbol, start, end) if float(bar[6]) <= now_ms and float(bar[0]) < end_ms]
        rows = [[float(bar[0]), float(bar[1]), float(bar[2]), float(bar[3]), float(bar[4]), float(bar[5])]
                for bar in bars]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(rows, separators=(",", ":")) + "\n", encoding="utf-8")
        return self.meta(Candles.parse(rows))

    def meta(self, candles: Candles) -> dict[str, Any]:
        relative = self.path.relative_to(REPO_ROOT).as_posix() if self.path.is_relative_to(REPO_ROOT) \
            else str(self.path)
        return {
            "file": relative,
            "sha256": self.sha256(),
            "bars": len(candles),
            "first": candles.open_time(0).date().isoformat(),
            "last": candles.open_time(len(candles) - 1).date().isoformat(),
        }


class LedgerBook:
    def __init__(self, data_dir: Path, trades: list[Trade], excluded: int, capital: float) -> None:
        self.data_dir = data_dir
        self.trades = trades
        self.excluded = excluded
        self.capital = capital

    @property
    def start(self) -> datetime:
        return min(trade.entry_ts for trade in self.trades)

    @property
    def end(self) -> datetime:
        return max(trade.exit_ts for trade in self.trades)

    @property
    def notional(self) -> float:
        return float(np.median([trade.notional for trade in self.trades]))

    @classmethod
    def load(cls, data_dir: Path) -> LedgerBook:
        database = data_dir / "trade_history.db"
        if not database.exists():
            raise FileNotFoundError(f"{database} is missing")
        connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
        try:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                "select id, timestamp, action, price, stop_loss, take_profit, quantity, quote_amount,"
                " execution_quality, reasoning from trade_history order by timestamp"
            ).fetchall()
        finally:
            connection.close()
        statistics_path = data_dir / "statistics.json"
        capital = DEFAULT_CAPITAL
        if statistics_path.exists():
            capital = float(json.loads(statistics_path.read_text(encoding="utf-8")).get("initial_capital",
                                                                                        DEFAULT_CAPITAL))
        trades: list[Trade] = []
        excluded = 0
        opened: sqlite3.Row | None = None
        for row in rows:
            action = str(row["action"] or "").upper()
            if action in ENTRY_SIGNALS:
                opened = row
                continue
            if action not in EXIT_SIGNALS or opened is None:
                continue
            if not closed_trade_is_eligible(
                    opened["execution_quality"], row["execution_quality"], str(row["reasoning"] or "")):
                excluded += 1
                opened = None
                continue
            pair = cls._pair(opened, row)
            opened = None
            if pair is None:
                excluded += 1
                continue
            trades.append(pair)
        return cls(data_dir, trades, excluded, capital)

    @staticmethod
    def _pair(opened: sqlite3.Row, closed: sqlite3.Row) -> Trade | None:
        entry_price = float(opened["price"] or 0.0)
        exit_price = float(closed["price"] or 0.0)
        if entry_price <= 0 or exit_price <= 0:
            return None
        quantity = float(opened["quantity"] or 0.0)
        filled = float(closed["quantity"] or 0.0)
        if filled > 0 and abs(filled - quantity) > max(1e-9, quantity * 0.01):
            quantity = filled
        notional = float(opened["quote_amount"] or 0.0) or quantity * entry_price
        return Trade(
            id=int(opened["id"]),
            side="LONG" if str(opened["action"]).upper() in LONG_ENTRY_SIGNALS else "SHORT",
            entry_ts=datetime.fromisoformat(str(opened["timestamp"])),
            exit_ts=datetime.fromisoformat(str(closed["timestamp"])),
            entry=entry_price,
            exit=exit_price,
            stop_loss=float(opened["stop_loss"]) if opened["stop_loss"] is not None else None,
            take_profit=float(opened["take_profit"]) if opened["take_profit"] is not None else None,
            quantity=quantity,
            notional=notional,
        )


class ExitPolicy:
    key = ""
    label = ""

    def horizon(self, trade: Trade, candles: Candles) -> tuple[int, int]:
        start = candles.first_open_at_or_after(trade.entry_ts)
        stop = candles.candle_containing(trade.exit_ts)
        return start, max(stop, start)

    def simulate(self, trade: Trade, candles: Candles, start: int, stop: int) -> Fill:
        raise NotImplementedError

    def fill(self, trade: Trade, index: int, candles: Candles, price: float) -> Fill:
        return Fill(trade.id, trade.side, trade.entry_ts, candles.close_time(index), trade.entry, price,
                    trade.quantity, trade.notional)


class AsBooked(ExitPolicy):
    key = "as_booked"
    label = "As booked (model exits)"

    def simulate(self, trade: Trade, candles: Candles, start: int, stop: int) -> Fill:  # noqa: ARG002
        return Fill(trade.id, trade.side, trade.entry_ts, trade.exit_ts, trade.entry, trade.exit,
                    trade.quantity, trade.notional)


class BracketPolicy(ExitPolicy):
    key = "initial_brackets"
    label = "Initial stop and target held to the booked exit"

    def simulate(self, trade: Trade, candles: Candles, start: int, stop: int) -> Fill:
        for index in range(start, stop + 1):
            hit = self._bracket_hit(trade, candles, index)
            if hit is not None:
                return self.fill(trade, index, candles, hit)
        return self.fill(trade, stop, candles, float(candles.closes[stop]))

    @staticmethod
    def _bracket_hit(trade: Trade, candles: Candles, index: int) -> float | None:
        high = float(candles.highs[index])
        low = float(candles.lows[index])
        long = trade.side == "LONG"
        if trade.stop_loss is not None and (low <= trade.stop_loss if long else high >= trade.stop_loss):
            return trade.stop_loss
        if trade.take_profit is not None and (high >= trade.take_profit if long else low <= trade.take_profit):
            return trade.take_profit
        return None


class StaleExit(ExitPolicy):
    def __init__(self, bars: int = 6) -> None:
        self.key = f"stale_exit_{bars}"
        self.label = f"Close after {bars} bars without a new extreme"
        self.bars = bars

    def simulate(self, trade: Trade, candles: Candles, start: int, stop: int) -> Fill:
        long = trade.side == "LONG"
        extreme: float | None = None
        stale = 0
        for index in range(start, stop + 1):
            close = float(candles.closes[index])
            better = extreme is None or (close > extreme if long else close < extreme)
            extreme = close if better else extreme
            stale = 0 if better else stale + 1
            in_profit = close > trade.entry if long else close < trade.entry
            if in_profit and stale >= self.bars:
                return self.fill(trade, index, candles, close)
        return self.fill(trade, stop, candles, float(candles.closes[stop]))


class AtrTrail(ExitPolicy):
    def __init__(self, multiple: float = 2.0, length: int = 14) -> None:
        self.key = f"atr_trail_{multiple:g}"
        self.label = f"Trail {multiple:g} x ATR({length}) from the initial stop, no target"
        self.multiple = multiple
        self.length = length

    def simulate(self, trade: Trade, candles: Candles, start: int, stop: int) -> Fill:
        if trade.stop_loss is None:
            return BracketPolicy().simulate(trade, candles, start, stop)
        atr = candles.atr(self.length)
        long = trade.side == "LONG"
        trail = trade.stop_loss
        for index in range(start, stop + 1):
            hit = self._stop_hit(trade, candles, index, trail)
            if hit is not None:
                return self.fill(trade, index, candles, hit)
            value = float(atr[index])
            if np.isnan(value):
                continue
            if long:
                trail = max(trail, float(candles.closes[index]) - self.multiple * value)
            else:
                trail = min(trail, float(candles.closes[index]) + self.multiple * value)
        return self.fill(trade, stop, candles, float(candles.closes[stop]))

    @staticmethod
    def _stop_hit(trade: Trade, candles: Candles, index: int, trail: float) -> float | None:
        if trade.side == "LONG":
            return trail if float(candles.lows[index]) <= trail else None
        return trail if float(candles.highs[index]) >= trail else None


class DonchianSystem:
    def __init__(self, entry: int = 20, exit: int = 10, stop_atr: float = 2.0) -> None:
        self.key = f"donchian_{entry}_{exit}"
        self.label = f"Donchian {entry}/{exit} breakout with a {stop_atr:g} x ATR(14) stop"
        self.entry = entry
        self.exit = exit
        self.stop_atr = stop_atr

    def run(self, candles: Candles, start: int, stop: int, notional: float) -> list[Fill]:
        atr = candles.atr(14)
        fills: list[Fill] = []
        position: Position | None = None
        for index in range(max(start, self.entry + 1), stop + 1):
            close = float(candles.closes[index])
            if position is None:
                position = self._entry(candles, index, close, float(atr[index]), notional)
                continue
            if self._should_exit(position, candles, index):
                fills.append(self._close(position, candles, index, close))
                position = None
        if position is not None:
            fills.append(self._close(position, candles, stop, float(candles.closes[stop])))
        return fills

    def _entry(self, candles: Candles, index: int, close: float, atr: float,
               notional: float) -> Position | None:
        upper = float(candles.highs[index - self.entry:index].max())
        lower = float(candles.lows[index - self.entry:index].min())
        if close > upper:
            return Position("LONG", close, candles.close_time(index), close - self.stop_atr * atr,
                            notional / close)
        if close < lower:
            return Position("SHORT", close, candles.close_time(index), close + self.stop_atr * atr,
                            notional / close)
        return None

    def _should_exit(self, position: Position, candles: Candles, index: int) -> bool:
        close = float(candles.closes[index])
        if position.side == "LONG":
            return close < float(candles.lows[index - self.exit:index].min()) or close <= position.stop
        return close > float(candles.highs[index - self.exit:index].max()) or close >= position.stop

    @staticmethod
    def _close(position: Position, candles: Candles, index: int, close: float) -> Fill:
        return Fill(0, position.side, position.entry_ts, candles.close_time(index), position.entry, close,
                    position.quantity, position.quantity * position.entry)


class RandomEntry:
    def __init__(self, seeds: int = RANDOM_SEEDS, seed: int = RANDOM_SEED) -> None:
        self.seeds = seeds
        self.seed = seed
        self.key = "random_entry"
        self.label = f"{seeds} random entries with the booked stop and target distances"

    def returns(self, trades: list[Trade], candles: Candles, first: int, last: int,
                capital: float) -> np.ndarray:
        generator = np.random.default_rng(self.seed)
        policy = BracketPolicy()
        totals = np.zeros(self.seeds)
        for trade in trades:
            start, stop = policy.horizon(trade, candles)
            length = stop - start + 1
            upper = last - length + 1
            if length <= 0 or upper <= first:
                continue
            starts = generator.integers(first, upper, size=self.seeds)
            for seed_index, start_index in enumerate(starts):
                fill = policy.simulate(self._rebase(trade, candles, int(start_index)), candles,
                                       int(start_index), int(start_index) + length - 1)
                totals[seed_index] += fill.pnl_pct() / 100 * trade.notional
        return totals / capital * 100

    @staticmethod
    def _rebase(trade: Trade, candles: Candles, index: int) -> Trade:
        entry = float(candles.closes[index])
        if trade.stop_loss is None or trade.take_profit is None:
            return Trade(trade.id, trade.side, candles.close_time(index), trade.exit_ts, entry, entry,
                         None, None, trade.quantity, trade.notional)
        stop_distance = abs(trade.entry - trade.stop_loss) / trade.entry
        target_distance = abs(trade.take_profit - trade.entry) / trade.entry
        sign = 1 if trade.side == "LONG" else -1
        return Trade(trade.id, trade.side, candles.close_time(index), trade.exit_ts, entry, entry,
                     entry * (1 - sign * stop_distance), entry * (1 + sign * target_distance),
                     trade.quantity, trade.notional)


class Arm:
    def __init__(self, key: str, label: str, fills: list[Fill]) -> None:
        self.key = key
        self.label = label
        self.fills = fills

    def rows(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for fill in self.fills:
            rows.append({
                "id": fill.trade_id,
                "timestamp": fill.entry_ts.isoformat(),
                "action": "BUY" if fill.side == "LONG" else "SELL",
                "price": fill.entry,
                "quantity": fill.quantity,
                "quote_amount": fill.notional,
                "execution_quality": None,
                "reasoning": "bench entry",
            })
            rows.append({
                "id": fill.trade_id,
                "timestamp": fill.exit_ts.isoformat(),
                "action": "CLOSE",
                "price": fill.exit,
                "quantity": fill.quantity,
                "quote_amount": 0.0,
                "execution_quality": None,
                "reasoning": "bench exit",
            })
        return rows

    def metrics(self, capital: float) -> dict[str, Any]:
        stats = StatisticsCalculator.calculate_from_history(self.rows(), capital)
        cost = sum(fill.notional for fill in self.fills) * 2 * (FEE_RATE + SLIPPAGE_RATE)
        net = stats.total_pnl_quote - cost
        return {
            "trades": stats.total_trades,
            "win_rate_pct": round(stats.win_rate, 2),
            "return_pct": round(stats.total_pnl_pct, 2),
            "return_usd": round(stats.total_pnl_quote, 2),
            "net_return_pct": round(net / capital * 100, 2) if capital else 0.0,
            "net_return_usd": round(net, 2),
            "profit_factor": round(stats.profit_factor, 2),
            "sharpe": round(stats.sharpe_ratio, 2),
            "max_drawdown_pct": round(stats.max_drawdown_pct, 2),
        }

    def per_trade(self) -> dict[int, float]:
        return {fill.trade_id: round(fill.pnl_pct(), 2) for fill in self.fills}


class BenchReport:
    def __init__(self, book: LedgerBook, candles: Candles, meta: dict[str, Any], arms: list[Arm],
                 random: dict[str, Any] | None) -> None:
        self.book = book
        self.candles = candles
        self.meta = meta
        self.arms = arms
        self.random = random

    def payload(self) -> dict[str, Any]:
        return {
            "schema": 1,
            "snapshot": self._snapshot_label(),
            "window": {"start": self.book.start.date().isoformat(), "end": self.book.end.date().isoformat()},
            "candles": self.meta,
            "costs": {"fee_pct_per_side": round(FEE_RATE * 100, 4),
                      "slippage_pct_per_side": round(SLIPPAGE_RATE * 100, 4),
                      "sides": 2},
            "ledger": {"counted_trades": len(self.book.trades), "excluded_trades": self.book.excluded,
                       "capital_usdc": self.book.capital,
                       "booked_exits_outside_candle": self.inconsistent_exits()},
            "arms": [{"key": arm.key, "label": arm.label, **arm.metrics(self.book.capital)}
                     for arm in self.arms],
            "random": self.random,
        }

    def markdown(self) -> str:
        payload = self.payload()
        counted = payload["ledger"]["counted_trades"]
        excluded = payload["ledger"]["excluded_trades"]
        window = payload["window"]
        lines = [
            "# Replay benchmark",
            "",
            f"Snapshot `{payload['snapshot']}`: {counted} counted trades, {excluded} excluded, window {window['start']} to {window['end']}.",
            f"Candles `{self.meta['file']}` ({self.meta['bars']} bars, sha256 `{str(self.meta['sha256'])[:16]}...`).",
            f"Costs: {payload['costs']['fee_pct_per_side']}% fee and {payload['costs']['slippage_pct_per_side']}% slippage per side, two sides a trade.",
            "Usage, flags and routine tasks: [README.md](README.md).",
            "",
            "```",
            f"python scripts/replay_bench.py --data-dir {payload['snapshot']}",
            "```",
            "",
            "## Arms",
            "",
            "| arm | trades | win rate | return | net of fees | profit factor | sharpe | max drawdown |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for arm in payload["arms"]:
            lines.append(f"| {arm['label']} | {arm['trades']} | {arm['win_rate_pct']:.2f}% | {arm['return_pct']:+.2f}% | {arm['net_return_pct']:+.2f}% | {arm['profit_factor']:.2f} | {arm['sharpe']:.2f} | {arm['max_drawdown_pct']:.2f}% |")
        lines += ["", "## How each arm is simulated", ""]
        lines += [
            "- **As booked** takes the ledger's own exit price and time, so it reproduces the published statistics; it is the reference every other arm is compared against.",
            "- **Initial stop and target** keeps the stop and target recorded on the entry row, ignores later stop updates and model exits, and ends at the booked exit candle.",
            "- **Stale exit** closes at the first 4h close in profit after the given number of bars without a new extreme in the trade's direction.",
            "- **ATR trail** starts at the recorded stop, ratchets by ATR on every close and has no target.",
            "- **Donchian** enters on a close beyond the entry-period high or low and leaves on the opposite exit-period extreme or its ATR stop; one position at a time.",
            "- **Buy and hold** holds the first candle's open to the last candle's close over the same window.",
        ]
        if self.random is not None:
            lines += [
                "",
                "## Random entries",
                "",
                f"Each booked trade is re-entered at a uniformly random 4h candle in the window with the same side, the same stop and target distances and the same holding length, over {self.random['seeds']} seeds. Percentiles of the total return:",
                "",
                f"- p5 {self.random['p5']:+.2f}% - p50 {self.random['p50']:+.2f}% - p95 {self.random['p95']:+.2f}%",
                f"- the booked result sits at the {self.random['percentile']:.0f}th percentile.",
            ]
        shown = [arm for arm in self.arms if arm.key != "buy_hold"][:4]
        columns = {arm.key: arm.per_trade() for arm in self.arms}
        lines += ["", "## Per trade", "", "| id | side | " + " | ".join(arm.key for arm in shown) + " |", "|---|---|" + "---|" * len(shown)]
        for trade in self.book.trades:
            cells = [self._cell(columns.get(arm.key, {}).get(trade.id)) for arm in shown]
            lines.append(f"| {trade.id} | {trade.side} | " + " | ".join(cells) + " |")
        lines += [
            "",
            "## Limits",
            "",
            f"- {counted} counted trades over {self._days()} days is a thin sample: this is a comparison, not evidence of an edge.",
            "- A bar that spans both the stop and the target is scored as a stop loss, so the simulated arms are not flattered by intrabar ordering.",
            "- Exit-policy arms start at the first candle that opens after the booked entry timestamp and end at the candle containing the booked exit. The Donchian control and buy-and-hold use the snapshot window's day span (midnight of the first date to midnight after the last date).",
            "- The Donchian control leaves on 4h closes only, without an intrabar stop.",
            "- Net of fees subtracts the configured fee and slippage on both sides of every trade.",
            f"- The booked exits of trades {payload['ledger']['booked_exits_outside_candle']} sit outside their own 4h candle: the ledger recorded a protective-order fill at a price these candles never traded. Every arm above replays the same candles, so those trades are the one place where the booked result and the candle data disagree.",
            "",
        ]
        return "\n".join(lines)

    def readme_block(self) -> str:
        payload = self.payload()
        lines = [
            BLOCK_START,
            "## Reproducible benchmark",
            "",
            f"`python scripts/replay_bench.py --data-dir {payload['snapshot']}` replays the frozen ledger against {len(payload['arms']) - 1} mechanical exit and entry rules on the same 4h candles. No network, no API key.",
            "",
            "| arm | trades | win rate | return | net of fees | profit factor | max drawdown |",
            "|---|---|---|---|---|---|---|",
        ]
        for arm in payload["arms"]:
            lines.append(f"| {arm['label']} | {arm['trades']} | {arm['win_rate_pct']:.2f}% | {arm['return_pct']:+.2f}% | {arm['net_return_pct']:+.2f}% | {arm['profit_factor']:.2f} | {arm['max_drawdown_pct']:.2f}% |")
        if self.random is not None:
            lines += ["", f"Random entries with the same geometry reach p5 {self.random['p5']:+.2f}%, p50 {self.random['p50']:+.2f}%, p95 {self.random['p95']:+.2f}%."]
        lines += ["", "Method, per-trade table and limits: [`results/bench/report.md`](results/bench/report.md).", BLOCK_END]
        return "\n".join(lines)

    def write(self, out_dir: Path, readme: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "bench.json").write_text(json.dumps(self.payload(), indent=2) + "\n", encoding="utf-8")
        (out_dir / "report.md").write_text(self.markdown(), encoding="utf-8")
        self._replace_block(readme, self.readme_block())

    def problems(self, out_dir: Path, readme: Path) -> list[str]:
        problems: list[str] = []
        stored = out_dir / "bench.json"
        expected = json.loads(stored.read_text(encoding="utf-8")) if stored.exists() else None
        if expected != self.payload():
            problems.append(f"{stored}: differs from a rerun of scripts/replay_bench.py")
        report = out_dir / "report.md"
        if not report.exists() or report.read_text(encoding="utf-8") != self.markdown():
            problems.append(f"{report}: differs from a rerun of scripts/replay_bench.py")
        block = self._read_block(readme)
        if block != self.readme_block():
            problems.append(f"{readme}: the bench block differs from a rerun of scripts/replay_bench.py")
        return problems

    def _days(self) -> int:
        return (self.book.end.date() - self.book.start.date()).days + 1

    def _snapshot_label(self) -> str:
        resolved = self.book.data_dir.resolve()
        if resolved.is_relative_to(REPO_ROOT):
            return resolved.relative_to(REPO_ROOT).as_posix()
        return resolved.as_posix()

    def validate_booked_exits(self) -> int:
        for trade in self.book.trades:
            index = self.candles.candle_containing(trade.exit_ts)
            high = float(self.candles.highs[index])
            low = float(self.candles.lows[index])
            if self._outside(trade, low, high):
                print(f"- trade {trade.id}: exit {trade.exit} outside {low}–{high} at "
                      f"{self.candles.open_time(index).isoformat()}")
        outside = self.inconsistent_exits()
        print(f"{len(self.book.trades) - len(outside)} of {len(self.book.trades)} booked exits sit inside "
              f"their own candle; {len(outside)} do not: {outside}")
        return 0

    def inconsistent_exits(self) -> list[int]:
        outside: list[int] = []
        for trade in self.book.trades:
            index = self.candles.candle_containing(trade.exit_ts)
            if self._outside(trade, float(self.candles.lows[index]), float(self.candles.highs[index])):
                outside.append(trade.id)
        return outside

    @staticmethod
    def _outside(trade: Trade, low: float, high: float) -> bool:
        return not low * 0.999 <= trade.exit <= high * 1.001

    @staticmethod
    def _cell(value: float | None) -> str:
        return "—" if value is None else f"{value:+.2f}%"

    @staticmethod
    def _read_block(path: Path) -> str | None:
        body = path.read_text(encoding="utf-8")
        if BLOCK_START not in body or BLOCK_END not in body:
            return None
        block = body.split(BLOCK_START, 1)[1].split(BLOCK_END, 1)[0]
        return f"{BLOCK_START}{block}{BLOCK_END}"

    @classmethod
    def _replace_block(cls, path: Path, block: str) -> None:
        body = path.read_text(encoding="utf-8")
        if BLOCK_START not in body or BLOCK_END not in body:
            raise ValueError(f"{path}: missing {BLOCK_START} or {BLOCK_END}")
        head, rest = body.split(BLOCK_START, 1)
        _, tail = rest.split(BLOCK_END, 1)
        path.write_text(f"{head}{block}{tail}", encoding="utf-8")

    @staticmethod
    def latest_snapshot() -> Path | None:
        candidates = [path for path in (REPO_ROOT / "results").glob("[0-9]*") if (path / "trade_history.db").exists()]
        if not candidates:
            return None
        return max(candidates, key=lambda path: path.name)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Replay the frozen ledger against mechanical exit and entry rules.")
    parser.add_argument("--data-dir", default=None, type=Path, help="frozen results/<date> snapshot")
    parser.add_argument("--market", default=None, help="market id prefix or label; default: the only active market")
    parser.add_argument("--candles", default=BENCH_DIR / CANDLE_NAME, type=Path)
    parser.add_argument("--out-dir", default=BENCH_DIR, type=Path)
    parser.add_argument("--readme", default=REPO_ROOT / "README.md", type=Path)
    parser.add_argument("--freeze", action="store_true", help="download the candles once and record their sha256")
    parser.add_argument("--write", action="store_true", help="rewrite bench.json, report.md and the README block")
    parser.add_argument("--check", action="store_true", help="fail when the stored output differs from a rerun")
    parser.add_argument("--validate", action="store_true", help="report booked exits outside their candle range")
    args = parser.parse_args(argv)

    if args.data_dir is not None and args.market is not None:
        parser.error("--data-dir cannot be combined with --market")
    if args.data_dir is not None:
        data_dir = args.data_dir
    elif args.market is not None:
        try:
            data_dir = MarketPaths.trading_dir(args.market)
        except LookupError as error:
            MarketPaths.report_lookup_error(error)
            return 2
    else:
        latest = BenchReport.latest_snapshot()
        if latest is not None:
            data_dir = latest
        else:
            try:
                data_dir = MarketPaths.trading_dir(None)
            except LookupError as error:
                MarketPaths.report_lookup_error(error)
                return 2
    market = MarketPaths.identity(data_dir)
    if market is None or (market.get("pair"), market.get("timeframe")) != BENCH_MARKET:
        held = f"{market.get('pair')} {market.get('timeframe')}" if market else "an unidentified market"
        print(f"the replay uses {BENCH_MARKET[0]} {BENCH_MARKET[1]} candles; {data_dir} holds {held}", file=sys.stderr)
        return 2
    book = LedgerBook.load(data_dir)
    store = CandleStore(args.candles)
    if args.freeze:
        start = book.start - timedelta(hours=4 * (WARMUP_BARS + 1))
        print(json.dumps(store.freeze("BTCUSDC", start, book.end + timedelta(days=1)), indent=2))
        return 0

    expected = None
    stored = args.out_dir / "bench.json"
    if stored.exists():
        expected = json.loads(stored.read_text(encoding="utf-8")).get("candles", {}).get("sha256")
    candles = store.load(expected)
    if len(candles) == 0:
        raise ValueError(f"{args.candles}: no candles")

    policies: list[ExitPolicy] = [AsBooked(), BracketPolicy(), StaleExit(6), AtrTrail(2.0)]
    arms: list[Arm] = []
    for policy in policies:
        fills: list[Fill] = []
        for trade in book.trades:
            start, stop = policy.horizon(trade, candles)
            if not candles.covers(start, stop):
                raise ValueError(f"trade {trade.id} falls outside {args.candles}")
            fills.append(policy.simulate(trade, candles, start, stop))
        arms.append(Arm(policy.key, policy.label, fills))

    first, last = candles.day_span(book.start, book.end)
    donchian = DonchianSystem()
    arms.append(Arm(donchian.key, donchian.label, donchian.run(candles, first, last, book.notional)))
    hold = Fill(0, "LONG", candles.open_time(first), candles.close_time(last), float(candles.opens[first]),
                float(candles.closes[last]), book.capital / float(candles.opens[first]), book.capital)
    arms.append(Arm("buy_hold", "Buy and hold over the same window", [hold]))

    random = RandomEntry()
    returns = random.returns(book.trades, candles, first, last, book.capital)
    booked = arms[0].metrics(book.capital)["return_pct"]
    random_summary = {
        "seeds": random.seeds,
        "p5": round(float(np.percentile(returns, 5)), 2),
        "p50": round(float(np.percentile(returns, 50)), 2),
        "p95": round(float(np.percentile(returns, 95)), 2),
        "percentile": round(float((returns < booked).mean() * 100), 1),
    }

    report = BenchReport(book, candles, store.meta(candles), arms, random_summary)

    if args.validate:
        return report.validate_booked_exits()

    if args.write:
        report.write(args.out_dir, args.readme)
        print(f"wrote {args.out_dir / 'bench.json'}, {args.out_dir / 'report.md'} and the README block")
        return 0

    if args.check:
        problems = report.problems(args.out_dir, args.readme)
        for line in problems:
            print(f"- {line}")
        if problems:
            return 1
        print(f"benchmark matches a rerun: {len(arms)} arms over {len(book.trades)} trades")
        return 0

    print(report.markdown())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
