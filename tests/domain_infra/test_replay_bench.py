from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from scripts.replay_bench import (
    Arm,
    AsBooked,
    AtrTrail,
    BenchReport,
    CandleStore,
    Candles,
    DonchianSystem,
    Fill,
    LedgerBook,
    StaleExit,
    Trade,
)

BASE = datetime(2026, 9, 20, 12, 0, tzinfo=timezone.utc)
SNAPSHOT = Path(__file__).resolve().parents[2] / "results" / "2026-12-08"
CANDLES = Path(__file__).resolve().parents[2] / "results" / "bench" / "BTCUSDC-4h.json"


def bar(index: int, open_price: float, high: float, low: float, close: float) -> list[float]:
    return [(BASE + timedelta(hours=4 * index)).timestamp() * 1000, open_price, high, low, close, 1.0]


def candles(*rows: list[float]) -> Candles:
    return Candles.parse(list(rows))


def trade(side: str = "LONG", entry: float = 100.0, stop: float = 95.0, target: float = 110.0) -> Trade:
    return Trade(
        id=1,
        side=side,
        entry_ts=BASE,
        exit_ts=BASE + timedelta(hours=8),
        entry=entry,
        exit=entry,
        stop_loss=stop,
        take_profit=target,
        quantity=1.0,
        notional=100.0,
    )


def test_a_target_hit_inside_the_horizon_closes_at_the_target() -> None:
    from scripts.replay_bench import BracketPolicy

    data = candles(bar(0, 100, 101, 99, 100), bar(1, 100, 111, 100, 110))
    start, stop = BracketPolicy().horizon(trade(), data)

    assert BracketPolicy().simulate(trade(), data, start, stop).exit == 110.0


def test_a_bar_that_spans_both_levels_fills_the_stop_first() -> None:
    from scripts.replay_bench import BracketPolicy

    data = candles(bar(0, 100, 101, 99, 100), bar(1, 100, 111, 94, 105))
    start, stop = BracketPolicy().horizon(trade(), data)

    assert BracketPolicy().simulate(trade(), data, start, stop).exit == 95.0


def test_an_untouched_trade_leaves_at_the_last_close_of_its_window() -> None:
    from scripts.replay_bench import BracketPolicy

    data = candles(bar(0, 100, 101, 99, 100), bar(1, 100, 101, 99, 100.5), bar(2, 100, 101, 99, 101.5))
    start, stop = BracketPolicy().horizon(trade(), data)

    assert BracketPolicy().simulate(trade(), data, start, stop).exit == 101.5


def test_a_short_target_is_reached_on_the_way_down() -> None:
    from scripts.replay_bench import BracketPolicy

    short = trade("SHORT", entry=100.0, stop=105.0, target=90.0)
    data = candles(bar(0, 100, 101, 99, 100), bar(1, 100, 100, 89, 90))
    start, stop = BracketPolicy().horizon(short, data)

    assert BracketPolicy().simulate(short, data, start, stop).exit == 90.0


def test_the_stale_exit_leaves_after_the_configured_bars_without_a_new_extreme() -> None:
    data = candles(bar(0, 100, 101, 99, 101), bar(1, 100, 102, 100, 102), bar(2, 100, 102, 100, 101.5),
                   bar(3, 100, 102, 100, 101.8), bar(4, 100, 102, 100, 101.9))
    start, stop = data.first_open_at_or_after(BASE), data.candle_containing(BASE + timedelta(hours=20))

    fill = StaleExit(2).simulate(trade(), data, start, stop)

    assert fill.exit == 101.8
    assert fill.exit_ts == data.close_time(3)


def test_the_atr_trail_never_exits_below_its_starting_stop() -> None:
    data = candles(
        bar(0, 100, 101, 99, 100),
        bar(1, 100, 106, 100, 105),
        bar(2, 105, 107, 104, 106),
        bar(3, 106, 107, 90, 91),
    )
    start, stop = data.first_open_at_or_after(BASE), data.candle_containing(BASE + timedelta(hours=12))

    fill = AtrTrail(2.0).simulate(trade(), data, start, stop)

    assert fill.exit >= 95.0


def test_the_day_span_covers_the_first_open_and_the_last_close_of_the_window() -> None:
    data = candles(bar(0, 100, 101, 99, 100), bar(1, 101, 102, 100, 101), bar(2, 102, 103, 101, 102))

    first, last = data.day_span(BASE, BASE + timedelta(hours=8))

    assert (first, last) == (0, 2)


def test_a_candle_file_is_rejected_when_its_hash_moved(tmp_path: Path) -> None:
    path = tmp_path / "candles.json"
    path.write_text(json.dumps([bar(0, 100, 101, 99, 100)]), encoding="utf-8")

    with pytest.raises(ValueError, match="sha256"):
        CandleStore(path).load("deadbeef")


def frozen_book(tmp_path: Path, exclude_second: bool) -> Path:
    data = tmp_path / "2026-09-20"
    data.mkdir(parents=True)
    (data / "statistics.json").write_text(json.dumps({"initial_capital": 10000.0}), encoding="utf-8")
    connection = sqlite3.connect(data / "trade_history.db")
    connection.execute(
        "create table trade_history (id integer primary key, timestamp text, action text, price real,"
        " stop_loss real, take_profit real, quantity real, quote_amount real, reasoning text,"
        " execution_quality text)"
    )
    quality = '{"eligible": false}' if exclude_second else None
    connection.executemany(
        "insert into trade_history (timestamp, action, price, stop_loss, take_profit, quantity, quote_amount,"
        " reasoning, execution_quality) values (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            ("2026-09-20T12:00:00+00:00", "BUY", 100.0, 95.0, 110.0, 1.0, 100.0, "entry", None),
            ("2026-09-20T16:00:00+00:00", "CLOSE_LONG", 110.0, 95.0, 110.0, 1.0, 100.0, "take_profit", None),
            ("2026-09-21T12:00:00+00:00", "SELL", 100.0, 105.0, 90.0, 1.0, 100.0, "entry", None),
            ("2026-09-21T16:00:00+00:00", "CLOSE_SHORT", 90.0, 105.0, 90.0, 1.0, 100.0, "take_profit", quality),
        ],
    )
    connection.commit()
    connection.close()
    return data


def test_the_book_pairs_entries_with_closes_and_counts_excluded_pairs(tmp_path: Path) -> None:
    book = LedgerBook.load(frozen_book(tmp_path, exclude_second=False))

    assert [item.side for item in book.trades] == ["LONG", "SHORT"]
    assert book.excluded == 0


def test_a_pair_with_a_divergent_fill_is_kept_out_of_the_book(tmp_path: Path) -> None:
    book = LedgerBook.load(frozen_book(tmp_path, exclude_second=True))

    assert len(book.trades) == 1
    assert book.excluded == 1


def test_the_booked_arm_reproduces_the_published_statistics() -> None:
    book = LedgerBook.load(SNAPSHOT)
    fills = [Fill(item.id, item.side, item.entry_ts, item.exit_ts, item.entry, item.exit, item.quantity,
                  item.notional) for item in book.trades]

    metrics = Arm("as_booked", "As booked", fills).metrics(book.capital)

    assert len(book.trades) == 25
    assert book.excluded == 8
    assert metrics["trades"] == 25
    assert metrics["win_rate_pct"] == 52.0
    assert metrics["return_pct"] == 0.65
    assert metrics["profit_factor"] == 1.58
    assert metrics["max_drawdown_pct"] == -0.34


def test_the_report_round_trips_through_its_own_check(tmp_path: Path) -> None:
    book = LedgerBook.load(SNAPSHOT)
    store = CandleStore(CANDLES)
    data = store.load(None)
    policies = [AsBooked(), StaleExit(6), AtrTrail(2.0)]
    arms = []
    for policy in policies:
        fills = []
        for item in book.trades:
            start, stop = policy.horizon(item, data)
            fills.append(policy.simulate(item, data, start, stop))
        arms.append(Arm(policy.key, policy.label, fills))
    first, last = data.day_span(book.start, book.end)
    arms.append(Arm(DonchianSystem().key, DonchianSystem().label,
                    DonchianSystem().run(data, first, last, book.notional)))
    readme = tmp_path / "README.md"
    readme.write_text("head\n<!-- bench:start -->\nstale\n<!-- bench:end -->\ntail\n", encoding="utf-8")
    report = BenchReport(book, data, store.meta(data), arms, None)

    report.write(tmp_path / "bench", readme)

    assert report.problems(tmp_path / "bench", readme) == []
    assert "stale" not in readme.read_text(encoding="utf-8")


def test_the_donchian_control_trades_a_breakout_then_leaves_on_the_opposite_extreme() -> None:
    rows = [bar(index, 100 + index, 101 + index, 99 + index, 100 + index) for index in range(21)]
    rows.append(bar(21, 121, 124, 120, 123))
    data = candles(*rows)

    fills = DonchianSystem(entry=20, exit=10, stop_atr=2.0).run(data, 0, 21, 1000.0)

    assert len(fills) == 1
    assert fills[0].side == "LONG"


def test_the_committed_benchmark_checks_out_without_the_network(monkeypatch: pytest.MonkeyPatch) -> None:
    import urllib.request

    from scripts.replay_bench import main

    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("the replay reached the network")

    monkeypatch.setattr(urllib.request, "urlopen", refuse)

    assert main(["--data-dir", str(SNAPSHOT), "--check"]) == 0


def test_the_replay_refuses_a_market_its_candles_do_not_describe(tmp_path, capsys) -> None:
    from scripts.replay_bench import main
    from src.config.markets import MarketSpec
    from src.utils.market_registry import MarketRegistry

    spec = MarketSpec("ETH/USDC", "1h", "binance", "default")
    registry = MarketRegistry(tmp_path / "data", "spot", False)
    registry.record_active([spec])
    trading = registry.market_dir(registry.market_id(spec)) / "trading"
    trading.mkdir(parents=True)

    assert main(["--data-dir", str(trading), "--check"]) == 2
    assert "holds ETH/USDC 1h" in capsys.readouterr().err
