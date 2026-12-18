from __future__ import annotations

import argparse
import json
import math
import sys
import urllib.request
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.market_paths import MarketPaths

BINANCE_KLINES = "https://api.binance.com/api/v3/klines"
HORIZONS = (("24h_godz", 24 * 60), ("3d_godz", 3 * 24 * 60), ("7d_godz", 7 * 24 * 60))
TIMEFRAME_MINUTES = {
    "1m": 1,
    "5m": 5,
    "15m": 15,
    "30m": 30,
    "1h": 60,
    "2h": 120,
    "4h": 240,
    "6h": 360,
    "8h": 480,
    "12h": 720,
    "1d": 1440,
    "1w": 10080,
}


@dataclass(frozen=True, slots=True)
class EvScenario:
    side: str
    stop_loss: float
    take_profit: float
    p_win: float
    clears_threshold: bool


@dataclass(frozen=True, slots=True)
class CycleRow:
    ts_ms: int
    signal: str
    scenarios: tuple[EvScenario, ...]


@dataclass(frozen=True, slots=True)
class SettlementWindow:
    bars: tuple[list[float], ...]
    first_slot_ms: int
    last_slot_ms: int
    frame_ms: int
    head_bar: list[float] | None
    tail_bar: list[float] | None
    head_required: bool
    tail_required: bool


class CycleMetricsReader:
    @staticmethod
    def parse_timestamp(value: Any) -> int:

        if not isinstance(value, str) or not value.strip():
            raise ValueError("missing decision timestamp")
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return int(parsed.astimezone(timezone.utc).timestamp() * 1000)

    @staticmethod
    def parse_scenarios(payload: Any) -> tuple[list[EvScenario], int]:

        scenarios: list[EvScenario] = []
        invalid = 0
        raw_scenarios = payload.get("scenarios") if isinstance(payload, dict) else None
        if not isinstance(raw_scenarios, list):
            return scenarios, invalid
        for raw in raw_scenarios:
            if not isinstance(raw, dict):
                invalid += 1
                continue
            side = str(raw.get("side") or "").upper()
            if side not in ("LONG", "SHORT"):
                invalid += 1
                continue
            try:
                stop_loss = float(raw["stop_loss"])
                take_profit = float(raw["take_profit"])
                p_win = float(raw["p_win"])
            except (KeyError, TypeError, ValueError):
                invalid += 1
                continue
            numbers = (stop_loss, take_profit, p_win)
            if any(not math.isfinite(number) for number in numbers):
                invalid += 1
                continue
            if stop_loss <= 0.0 or take_profit <= 0.0 or not 0.0 <= p_win <= 1.0:
                invalid += 1
                continue
            scenarios.append(EvScenario(
                side=side,
                stop_loss=stop_loss,
                take_profit=take_profit,
                p_win=p_win,
                clears_threshold=raw.get("clears_threshold") is True,
            ))
        return scenarios, invalid

    @classmethod
    def load(cls, path: Path, symbol: str | None = None) -> tuple[list[CycleRow], str, dict[str, int]]:

        rows: list[CycleRow] = []
        symbols: set[str] = set()
        stats = defaultdict(int)
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            stats["lines"] += 1
            try:
                record = json.loads(line)
            except ValueError:
                stats["invalid_json"] += 1
                continue
            if not isinstance(record, dict):
                stats["invalid_json"] += 1
                continue
            row_symbol = str(record.get("symbol") or "").strip()
            if symbol is not None and row_symbol != symbol:
                stats["other_symbol_rows"] += 1
                continue
            symbols.add(row_symbol)
            try:
                ts_ms = cls.parse_timestamp(record.get("ts"))
            except (TypeError, ValueError):
                stats["missing_or_bad_ts"] += 1
                continue
            stats["symbol_rows"] += 1
            diagnostics = record.get("ev_diagnostics")
            if not isinstance(diagnostics, dict):
                stats["rows_without_ev"] += 1
                continue
            scenarios, invalid = cls.parse_scenarios(diagnostics)
            stats["invalid_scenarios"] += invalid
            if not scenarios:
                stats["rows_without_usable_scenarios"] += 1
                continue
            rows.append(CycleRow(
                ts_ms=ts_ms,
                signal=str(record.get("signal") or "").upper(),
                scenarios=tuple(scenarios),
            ))
        if symbol is None:
            if len(symbols) > 1:
                listed = ", ".join(sorted(item or "<brak>" for item in symbols))
                raise ValueError(f"cycles contain several symbols ({listed}); pass --symbol")
            symbol = next(iter(symbols), "")
        rows.sort(key=lambda row: row.ts_ms)
        return rows, symbol, dict(stats)


class CandleSeries:
    def __init__(
        self,
        bars: list[list[float]],
        as_of_ms: int | None = None,
        dropped_unclosed: int = 0,
    ) -> None:

        self.bars: list[list[float]] = sorted(bars, key=lambda bar: bar[0])
        self.as_of_ms = as_of_ms
        self.dropped_unclosed = dropped_unclosed

    @staticmethod
    def normalize_bars(raw_bars: Any) -> tuple[list[list[float]], int]:

        normalized: list[list[float]] = []
        invalid = 0
        if not isinstance(raw_bars, list):
            return normalized, 1
        for raw in raw_bars:
            if not isinstance(raw, (list, tuple)) or len(raw) < 5:
                invalid += 1
                continue
            try:
                open_ms = int(raw[0])
                prices = [float(value) for value in raw[1:5]]
            except (TypeError, ValueError):
                invalid += 1
                continue
            if open_ms < 0 or any(not math.isfinite(price) for price in prices):
                invalid += 1
                continue
            open_price, high, low, close = prices
            if (
                any(price <= 0.0 for price in prices)
                or high < low
                or not low <= open_price <= high
                or not low <= close <= high
            ):
                invalid += 1
                continue
            normalized.append([open_ms, open_price, high, low, close])
        return normalized, invalid

    @classmethod
    def load_snapshot(cls, path: Path, symbol: str, timeframe: str) -> tuple[CandleSeries, int]:

        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise TypeError(f"{path}: snapshot must be a JSON object")
        snapshot_symbol = str(payload.get("symbol") or "")
        snapshot_frame = str(payload.get("timeframe") or "")
        if snapshot_symbol and snapshot_symbol != symbol:
            raise ValueError(f"{path}: snapshot symbol {snapshot_symbol} does not match {symbol}")
        if snapshot_frame and snapshot_frame != timeframe:
            raise ValueError(f"{path}: snapshot timeframe {snapshot_frame} does not match {timeframe}")
        as_of_raw = payload.get("as_of")
        if not isinstance(as_of_raw, str) or not as_of_raw.strip():
            raise ValueError(f"{path}: snapshot has no as_of timestamp")
        as_of_ms = CycleMetricsReader.parse_timestamp(as_of_raw)
        bars, invalid = cls.normalize_bars(payload.get("bars"))
        series = cls(bars, as_of_ms=as_of_ms)
        frame_ms = TIMEFRAME_MINUTES[timeframe] * 60_000
        return series.closed_copy(frame_ms), invalid

    def closed_copy(self, frame_ms: int) -> CandleSeries:

        if self.as_of_ms is None:
            return self
        closed: list[list[float]] = []
        dropped = 0
        for bar in self.bars:
            if int(bar[0]) + frame_ms <= self.as_of_ms:
                closed.append(bar)
            else:
                dropped += 1
        return CandleSeries(closed, as_of_ms=self.as_of_ms, dropped_unclosed=self.dropped_unclosed + dropped)

    def save_snapshot(self, path: Path, symbol: str, timeframe: str, source: str) -> None:

        frame_ms = TIMEFRAME_MINUTES[timeframe] * 60_000
        as_of_ms = self.as_of_ms
        if as_of_ms is None:
            as_of_ms = max(
                (int(bar[0]) + frame_ms for bar in self.bars),
                default=int(datetime.now(timezone.utc).timestamp() * 1000),
            )
        payload = {
            "symbol": symbol,
            "timeframe": timeframe,
            "source": source,
            "as_of": datetime.fromtimestamp(as_of_ms / 1000, tz=timezone.utc).isoformat(),
            "bars": self.bars,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def deduplicated(self) -> tuple[list[list[float]], int]:

        unique: dict[int, list[float]] = {}
        duplicates = 0
        for bar in self.bars:
            key = int(bar[0])
            if key in unique:
                duplicates += 1
                continue
            unique[key] = bar
        return [unique[key] for key in sorted(unique)], duplicates

    def settlement_window(self, ts_ms: int, horizon_minutes: int, frame_minutes: int) -> SettlementWindow:

        window_end_ms = ts_ms + horizon_minutes * 60_000
        frame_ms = frame_minutes * 60_000
        first_slot = ((ts_ms + frame_ms - 1) // frame_ms) * frame_ms
        last_slot = ((window_end_ms - frame_ms) // frame_ms) * frame_ms
        bars_by_open = {int(bar[0]): bar for bar in self.bars}
        bars = tuple(
            bars_by_open[slot]
            for slot in range(first_slot, last_slot + 1, frame_ms)
            if slot in bars_by_open
        ) if last_slot >= first_slot else ()
        head_required = ts_ms % frame_ms != 0
        head_bar = bars_by_open.get((ts_ms // frame_ms) * frame_ms) if head_required else None
        covered_end = last_slot + frame_ms if last_slot >= first_slot else ts_ms
        tail_required = covered_end < window_end_ms
        tail_bar = bars_by_open.get((window_end_ms // frame_ms) * frame_ms) if tail_required else None
        return SettlementWindow(
            bars=bars,
            first_slot_ms=first_slot,
            last_slot_ms=last_slot,
            frame_ms=frame_ms,
            head_bar=head_bar,
            tail_bar=tail_bar,
            head_required=head_required,
            tail_required=tail_required,
        )


class BinanceCandleFetcher:
    @staticmethod
    def exchange_symbol(symbol: str) -> str:

        return symbol.replace("/", "").strip().upper()

    @classmethod
    def fetch(cls, symbol: str, timeframe: str, start_ms: int, end_ms: int) -> CandleSeries:

        frame_ms = TIMEFRAME_MINUTES[timeframe] * 60_000
        cursor = start_ms
        bars: list[list[float]] = []
        while cursor < end_ms:
            url = (
                f"{BINANCE_KLINES}?symbol={cls.exchange_symbol(symbol)}&interval={timeframe}"
                f"&startTime={cursor}&limit=1000"
            )
            with urllib.request.urlopen(url, timeout=30) as response:
                batch = json.loads(response.read())
            if not batch:
                break
            for kline in batch:
                bars.append([int(kline[0]), float(kline[1]), float(kline[2]), float(kline[3]), float(kline[4])])
            next_cursor = int(batch[-1][0]) + frame_ms
            if next_cursor <= cursor:
                break
            cursor = next_cursor
        as_of_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
        normalized, _invalid = CandleSeries.normalize_bars(bars)
        in_range = [bar for bar in normalized if int(bar[0]) < end_ms]
        closed = [bar for bar in in_range if int(bar[0]) + frame_ms <= as_of_ms]
        return CandleSeries(closed, as_of_ms=as_of_ms, dropped_unclosed=len(in_range) - len(closed))


class ScenarioEvaluator:
    @staticmethod
    def hit(side: str, stop_loss: float, take_profit: float, bars: list[list[float]]) -> str | None:

        for bar in bars:
            _open_ms, _open_price, high, low, _close = bar
            if side == "LONG":
                hit_stop = low <= stop_loss
                hit_target = high >= take_profit
            else:
                hit_stop = high >= stop_loss
                hit_target = low <= take_profit
            if hit_stop and hit_target:
                return "stop_loss"
            if hit_stop:
                return "stop_loss"
            if hit_target:
                return "take_profit"
        return None

    @classmethod
    def outcome(cls, scenario: EvScenario, window: SettlementWindow) -> str:

        def touches(bar: list[float]) -> bool:
            return cls.hit(scenario.side, scenario.stop_loss, scenario.take_profit, [bar]) is not None

        if window.head_required and (window.head_bar is None or touches(window.head_bar)):
            return "missing_data"
        bars_by_open = {int(bar[0]): bar for bar in window.bars}
        if window.first_slot_ms <= window.last_slot_ms:
            for slot in range(window.first_slot_ms, window.last_slot_ms + 1, window.frame_ms):
                bar = bars_by_open.get(slot)
                if bar is None:
                    return "missing_data"
                hit = cls.hit(scenario.side, scenario.stop_loss, scenario.take_profit, [bar])
                if hit is not None:
                    return hit
        if window.tail_required and (window.tail_bar is None or touches(window.tail_bar)):
            return "missing_data"
        return "expired"


class EvOutcomeReport:
    def __init__(
        self,
        rows: list[CycleRow],
        series: CandleSeries,
        symbol: str,
        timeframe: str,
        stats: dict[str, int],
        invalid_bars: int,
        settlement_timeframe: str = "1m",
    ) -> None:

        self.rows = rows
        self.series = series
        self.symbol = symbol
        self.timeframe = timeframe
        self.settlement_timeframe = settlement_timeframe
        self.stats = dict(stats)
        self.invalid_bars = invalid_bars
        self.frame_minutes = TIMEFRAME_MINUTES[settlement_timeframe]
        self.records: list[dict[str, Any]] = []
        self.ignored_duplicates = 0
        self.dropped_unclosed_bars = 0
        self._evaluate()

    def _evaluate(self) -> None:

        unique_bars, self.ignored_duplicates = self.series.deduplicated()
        source = CandleSeries(
            unique_bars,
            as_of_ms=self.series.as_of_ms,
            dropped_unclosed=self.series.dropped_unclosed,
        )
        self.clean_series = source.closed_copy(self.frame_minutes * 60_000)
        self.dropped_unclosed_bars = self.clean_series.dropped_unclosed
        for analysis_index, row in enumerate(self.rows):
            for scenario in row.scenarios:
                outcomes = {}
                for horizon_key, horizon_minutes in HORIZONS:
                    window = self.clean_series.settlement_window(
                        row.ts_ms, horizon_minutes, self.frame_minutes
                    )
                    outcomes[horizon_key] = ScenarioEvaluator.outcome(scenario, window)
                self.records.append({
                    "analysis_index": analysis_index,
                    "signal": row.signal,
                    "side": scenario.side,
                    "p_win": scenario.p_win,
                    "clears_threshold": scenario.clears_threshold,
                    "outcomes": outcomes,
                })

    @staticmethod
    def _metrics(records: list[dict[str, Any]], horizon_key: str) -> dict[str, Any]:

        analyses = {record["analysis_index"] for record in records}
        counts = {"take_profit": 0, "stop_loss": 0, "expired": 0, "missing_data": 0}
        resolved_p = []
        resolved_outcomes = []
        for record in records:
            status = record["outcomes"][horizon_key]
            counts[status] += 1
            if status in ("take_profit", "stop_loss"):
                resolved_p.append(record["p_win"])
                resolved_outcomes.append(1.0 if status == "take_profit" else 0.0)
        resolved = len(resolved_p)
        hit_rate = sum(resolved_outcomes) / resolved if resolved else None
        mean_p_win = sum(resolved_p) / resolved if resolved else None
        brier = (
            sum((p_win - outcome) ** 2 for p_win, outcome in zip(resolved_p, resolved_outcomes)) / resolved
            if resolved else None
        )
        return {
            "analyses": len(analyses),
            "scenarios": len(records),
            "resolved": resolved,
            "take_profit": counts["take_profit"],
            "stop_loss": counts["stop_loss"],
            "unresolved": counts["expired"] + counts["missing_data"],
            "expired": counts["expired"],
            "missing_data": counts["missing_data"],
            "tp_rate": hit_rate,
            "mean_p_win": mean_p_win,
            "brier": brier,
        }

    def _table(self, predicate: Any) -> dict[str, dict[str, dict[str, Any]]]:

        selected = [record for record in self.records if predicate(record)]
        return {
            side: {
                horizon_key: self._metrics([record for record in selected if record["side"] == side], horizon_key)
                for horizon_key, _minutes in HORIZONS
            }
            for side in ("LONG", "SHORT")
        }

    def data(self) -> dict[str, Any]:

        as_of = (
            datetime.fromtimestamp(self.series.as_of_ms / 1000, tz=timezone.utc).isoformat()
            if self.series.as_of_ms is not None
            else None
        )
        return {
            "symbol": self.symbol,
            "timeframe": self.timeframe,
            "settlement_timeframe": self.settlement_timeframe,
            "as_of": as_of,
            "rows": dict(sorted(self.stats.items())),
            "invalid_bars": self.invalid_bars,
            "dropped_unclosed_bars": self.dropped_unclosed_bars,
            "ignored_duplicate_bars": self.ignored_duplicates,
            "evaluated_analyses": len(self.rows),
            "evaluated_scenarios": len(self.records),
            "tables": {
                "all": self._table(lambda _record: True),
                "hold_clears": self._table(lambda record: record["signal"] == "HOLD" and record["clears_threshold"]),
                "hold_not_clears": self._table(lambda record: record["signal"] == "HOLD" and not record["clears_threshold"]),
            },
        }

    @staticmethod
    def _percent(value: float | None) -> str:

        return "-" if value is None else f"{value * 100:.1f}%"

    @staticmethod
    def _number(value: float | None) -> str:

        return "-" if value is None else f"{value:.3f}"

    def _markdown_table(self, title: str, table: dict[str, dict[str, dict[str, Any]]]) -> list[str]:

        lines = [
            f"## {title}",
            "",
            (
                "| Strona | Horyzont | Analizy | Scenariusze | TP | SL | Po horyzoncie | Brak danych | "
                "Śr. p_win (rozstrzygnięte) | Trafienia TP | Brier |"
            ),
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for side in ("LONG", "SHORT"):
            for horizon_key, _minutes in HORIZONS:
                metrics = table[side][horizon_key]
                lines.append(
                    f"| {side} | {horizon_key} | {metrics['analyses']} | {metrics['scenarios']} | "
                    f"{metrics['take_profit']} | {metrics['stop_loss']} | {metrics['expired']} | "
                    f"{metrics['missing_data']} | {self._percent(metrics['mean_p_win'])} | "
                    f"{self._percent(metrics['tp_rate'])} | {self._number(metrics['brier'])} |"
                )
        return lines

    def markdown(self) -> str:

        data = self.data()
        rows = data["rows"]
        lines = [
            (
                f"# Rozliczenie scenariuszy EV — {self.symbol} {self.timeframe} "
                f"(rozliczenie {self.settlement_timeframe})"
            ),
            "",
            (
                f"Wiersze pliku: {rows.get('lines', 0)}; wiersze tej pary: {rows.get('symbol_rows', 0)}; "
                f"analizy z co najmniej jednym poprawnym scenariuszem: {data['evaluated_analyses']}; "
                f"scenariusze: {data['evaluated_scenarios']}; as_of źródła: {data['as_of']}."
            ),
            "",
            (
                f"Pominięte: bez EV {rows.get('rows_without_ev', 0) + rows.get('rows_without_usable_scenarios', 0)}, "
                f"bez poprawnego ts {rows.get('missing_or_bad_ts', 0)}, zły JSON {rows.get('invalid_json', 0)}, "
                f"inne symbole {rows.get('other_symbol_rows', 0)}. Nieprawidłowe scenariusze: "
                f"{rows.get('invalid_scenarios', 0)}. Nieprawidłowe świece: {self.invalid_bars}; "
                f"niezamknięte przed as_of (odrzucone): {data['dropped_unclosed_bars']}; "
                f"zduplikowane świece (pierwsza zachowana): {data['ignored_duplicate_bars']}."
            ),
            "",
            (
                f"Rozliczenie używa zamkniętych świec {self.settlement_timeframe} w pełni wewnątrz okna "
                "`[ts, ts + horyzont]`: pierwszy pełny slot zaczyna się nie wcześniej niż `ts`, a ostatni kończy "
                "nie później niż koniec horyzontu. Świeca częściowa na początku albo końcu okna jest sprawdzana: "
                "jeśli dotknęłaby poziomu, wynik to `Brak danych`, bo z OHLC nie da się ustalić, czy trafienie "
                "nastąpiło po decyzji i przed końcem horyzontu. Brak świecy w pełnym oknie przed pierwszym "
                "trafieniem daje `Brak danych`; luka po już rozstrzygniętym trafieniu go nie zmienia. LONG jest "
                "rozstrzygnięty, gdy `low <= SL` albo `high >= TP`; SHORT symetrycznie. Gdy jedna świeca dotyka "
                "obu poziomów, rozstrzyga SL. `Po horyzoncie` to brak trafienia przy pełnym pokryciu świecami, "
                "`Brak danych` to brak rozstrzygnięcia przy niejednoznacznej granicy, dziurze lub niepełnym "
                "pokryciu. Nierozstrzygnięte nie wchodzą do średniego p_win, trafień TP ani Brier. Scenariusze "
                "z jednej analizy są skorelowane, a cykle widzą częściowo tę samą przyszłość; mianownik to liczba "
                "scenariuszy, nie niezależnych prób."
            ),
            "",
            "Scenariusz to diagnostyka modelowych poziomów i deklarowanego p_win, nie zlecenie ani wynik konta.",
            "",
        ]
        lines.extend(self._markdown_table("Wszystkie analizy", data["tables"]["all"]))
        lines.append("")
        lines.extend(self._markdown_table(
            "HOLD: scenariusz przekraczał próg netto (clears_threshold = true)",
            data["tables"]["hold_clears"],
        ))
        lines.append("")
        lines.extend(self._markdown_table(
            "HOLD: scenariusz nie przekraczał progu netto (clears_threshold = false)",
            data["tables"]["hold_not_clears"],
        ))
        return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:

    parser = argparse.ArgumentParser(
        description="Rozlicz scenariusze EV (LONG/SHORT) z cycles.jsonl na przyszłych świecach. Tylko odczyt; bez LLM."
    )
    parser.add_argument("--cycles", default=None, type=Path)
    parser.add_argument("--market", default=None, help="market id prefix or label; default: the only active market")
    parser.add_argument("--symbol", default=None, help="np. BTC/USDC; wymagane dla pliku z wieloma symbolami")
    parser.add_argument(
        "--timeframe", default=None, choices=sorted(TIMEFRAME_MINUTES),
        help="interwał analizy (etykieta raportu)",
    )
    parser.add_argument(
        "--settlement-timeframe", default="1m", choices=sorted(TIMEFRAME_MINUTES),
        help="interwał świec do rozliczenia TP/SL (domyślnie 1m)",
    )
    parser.add_argument("--candles", default=None, type=Path, help="zamrożony snapshot JSON zamiast pobierania")
    parser.add_argument("--save-candles", default=None, type=Path, help="zapisz pobrany snapshot świec do pliku")
    parser.add_argument("--out", default=None, type=Path, help="zapisz raport Markdown")
    parser.add_argument("--json-out", default=None, type=Path, help="zapisz dane raportu jako JSON")
    args = parser.parse_args(argv)

    if args.cycles is not None and args.market is not None:
        parser.error("--cycles cannot be combined with --market")
    if args.cycles is not None:
        cycles_path = args.cycles
        symbol = args.symbol
        timeframe = args.timeframe or "4h"
    else:
        try:
            location = MarketPaths.locate(args.market)
        except LookupError as error:
            MarketPaths.report_lookup_error(error)
            return 2
        cycles_path = location.trading_dir / "metrics" / "cycles.jsonl"
        symbol = args.symbol or location.pair
        timeframe = args.timeframe or location.timeframe
    try:
        rows, symbol, stats = CycleMetricsReader.load(cycles_path, symbol)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if not rows:
        print("Brak analiz z poprawnymi scenariuszami EV.")
        return 1
    settlement = args.settlement_timeframe
    if args.candles is not None:
        series, invalid_bars = CandleSeries.load_snapshot(args.candles, symbol, settlement)
    else:
        frame_ms = TIMEFRAME_MINUTES[settlement] * 60_000
        start_ms = (min(row.ts_ms for row in rows) // frame_ms) * frame_ms - frame_ms
        end_ms = max(row.ts_ms for row in rows) + max(minutes for _key, minutes in HORIZONS) * 60_000 + frame_ms
        try:
            series = BinanceCandleFetcher.fetch(symbol, settlement, start_ms, end_ms)
        except Exception as error:  # noqa: BLE001
            parser.error(f"nie udało się pobrać świec z Binance: {error}")
        invalid_bars = 0
        if args.save_candles is not None:
            series.save_snapshot(args.save_candles, symbol, settlement, "binance-public-klines")
    if not series.bars:
        parser.error("brak świec w źródle")
    report = EvOutcomeReport(
        rows, series, symbol, timeframe, stats, invalid_bars, settlement_timeframe=settlement
    )
    markdown = report.markdown()
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(markdown, encoding="utf-8")
    else:
        print(markdown, end="")
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(report.data(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
