import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from scripts.ev_outcome_report import (
    CandleSeries,
    CycleMetricsReader,
    EvOutcomeReport,
    EvScenario,
    ScenarioEvaluator,
    main,
)


MINUTE_MS = 60_000


def ms(value: str) -> int:

    return int(datetime.fromisoformat(value).astimezone(timezone.utc).timestamp() * 1000)


def minute_bars(
    start_utc: str,
    count: int,
    overrides: dict[int, tuple[float, float]] | None = None,
    base: tuple[float, float, float, float] = (100.0, 101.0, 99.0, 100.0),
) -> list[list[float]]:

    start = ms(start_utc)
    bars = []
    for index in range(count):
        open_price, high, low, close = base
        if overrides and index in overrides:
            high, low = overrides[index]
        bars.append([start + index * MINUTE_MS, open_price, high, low, close])
    return bars


def write_cycles(path: Path, rows: list[dict]) -> None:

    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


ROWS = [
    {
        "ts": "2026-12-15T03:03:00+00:00",
        "symbol": "BTC/USDC",
        "signal": "HOLD",
        "ev_diagnostics": {
            "scenarios": [
                {"side": "LONG", "stop_loss": 95.0, "take_profit": 105.0, "p_win": 0.4, "clears_threshold": True},
                {"side": "SHORT", "stop_loss": 105.0, "take_profit": 95.0, "p_win": 0.6, "clears_threshold": False},
            ]
        },
    },
    {
        "ts": "2026-12-15T04:03:00+00:00",
        "symbol": "BTC/USDC",
        "signal": "HOLD",
        "ev_diagnostics": {
            "scenarios": [
                {"side": "LONG", "stop_loss": 90.0, "take_profit": 110.0, "p_win": 0.7, "clears_threshold": False},
            ]
        },
    },
    {"ts": "2026-12-15T03:03:00+00:00", "symbol": "ETH/USDT", "signal": "HOLD", "ev_diagnostics": {"scenarios": []}},
]


def scenario(side: str, stop_loss: float, take_profit: float, p_win: float = 0.5) -> EvScenario:

    return EvScenario(side=side, stop_loss=stop_loss, take_profit=take_profit, p_win=p_win, clears_threshold=False)


@pytest.mark.parametrize(
    ("side", "stop_loss", "take_profit", "bar", "expected"),
    [
        pytest.param("LONG", 95.0, 105.0, [0, 100.0, 106.0, 96.0, 100.0], "take_profit", id="long-target"),
        pytest.param("LONG", 95.0, 105.0, [0, 100.0, 106.0, 94.0, 100.0], "stop_loss", id="long-both-levels"),
        pytest.param("LONG", 95.0, 105.0, [0, 90.0, 92.0, 88.0, 91.0], "stop_loss", id="long-gap-through-stop"),
        pytest.param("SHORT", 105.0, 95.0, [0, 100.0, 106.0, 94.0, 100.0], "stop_loss", id="short-both-levels"),
        pytest.param("SHORT", 105.0, 95.0, [0, 100.0, 101.0, 94.0, 96.0], "take_profit", id="short-target"),
        pytest.param("SHORT", 105.0, 95.0, [0, 108.0, 109.0, 107.0, 108.0], "stop_loss", id="short-gap-through-stop"),
        pytest.param("LONG", 95.0, 105.0, [0, 100.0, 101.0, 99.0, 100.0], None, id="neither-level"),
    ],
)
def test_scenario_evaluator_handles_both_sides_and_intrabar_order(side, stop_loss, take_profit, bar, expected):

    assert ScenarioEvaluator.hit(side, stop_loss, take_profit, [bar]) == expected


def test_settlement_window_uses_only_full_bars_and_marks_partial_edges():
    start = "2026-12-15T03:03:00+00:00"
    series = CandleSeries(minute_bars(start, 24 * 60 + 2))
    ts_ms = ms("2026-12-15T03:03:30+00:00")

    window = series.settlement_window(ts_ms, 24 * 60, 1)

    assert window.head_required is True
    assert int(window.head_bar[0]) == ms(start)
    assert window.tail_required is True
    assert int(window.tail_bar[0]) == ms("2026-12-16T03:03:00+00:00")
    assert window.first_slot_ms == ms("2026-12-15T03:04:00+00:00")
    assert window.last_slot_ms == ms("2026-12-16T03:02:00+00:00")
    assert len(window.bars) == 1439


def test_a_touch_in_the_partial_bars_is_ambiguous_missing_data():
    start = "2026-12-15T03:03:00+00:00"
    ts_ms = ms("2026-12-15T03:03:30+00:00")
    long_tp = scenario("LONG", 95.0, 105.0)

    head_touch = CandleSeries(minute_bars(start, 24 * 60 + 2, {0: (106.0, 99.0)}))
    window = head_touch.settlement_window(ts_ms, 24 * 60, 1)
    assert ScenarioEvaluator.outcome(long_tp, window) == "missing_data"

    head_flat_then_hit = CandleSeries(minute_bars(start, 24 * 60 + 2, {1: (106.0, 99.0)}))
    window = head_flat_then_hit.settlement_window(ts_ms, 24 * 60, 1)
    assert ScenarioEvaluator.outcome(long_tp, window) == "take_profit"

    missing_head = CandleSeries(minute_bars(start, 24 * 60 + 2)[1:])
    window = missing_head.settlement_window(ts_ms, 24 * 60, 1)
    assert ScenarioEvaluator.outcome(long_tp, window) == "missing_data"

    tail_index = 24 * 60
    tail_touch = CandleSeries(minute_bars(start, 24 * 60 + 2, {tail_index: (106.0, 99.0)}))
    window = tail_touch.settlement_window(ts_ms, 24 * 60, 1)
    assert ScenarioEvaluator.outcome(long_tp, window) == "missing_data"

    tail_flat = CandleSeries(minute_bars(start, 24 * 60 + 2))
    window = tail_flat.settlement_window(ts_ms, 24 * 60, 1)
    assert ScenarioEvaluator.outcome(long_tp, window) == "expired"

    missing_tail = CandleSeries(minute_bars(start, 24 * 60))
    window = missing_tail.settlement_window(ts_ms, 24 * 60, 1)
    assert ScenarioEvaluator.outcome(long_tp, window) == "missing_data"


def test_gap_before_the_first_hit_is_missing_data_and_gap_after_a_hit_changes_nothing():
    start = "2026-12-15T03:00:00+00:00"
    ts_ms = ms(start)
    long_tp = scenario("LONG", 95.0, 105.0)
    bars = minute_bars(start, 60, {20: (106.0, 99.0)})

    before_hit = CandleSeries(bars[:10] + bars[11:])
    window = before_hit.settlement_window(ts_ms, 60, 1)
    assert ScenarioEvaluator.outcome(long_tp, window) == "missing_data"

    after_hit = CandleSeries(bars[:30] + bars[31:])
    window = after_hit.settlement_window(ts_ms, 60, 1)
    assert ScenarioEvaluator.outcome(long_tp, window) == "take_profit"

    no_hit_with_gap = CandleSeries(minute_bars(start, 60)[:10] + minute_bars(start, 60)[11:])
    window = no_hit_with_gap.settlement_window(ts_ms, 60, 1)
    assert ScenarioEvaluator.outcome(long_tp, window) == "missing_data"


def test_first_full_minute_after_the_decision_resolves_before_a_later_bar_touching_both_levels():
    start = "2026-12-14T01:01:00+00:00"
    bars = minute_bars(
        start,
        24 * 60 + 2,
        {
            0: (1478.00, 1470.00),
            1: (1478.00, 1458.33),
            59: (1490.00, 1450.00),
        },
        base=(1475.92, 1476.00, 1470.00, 1475.00),
    )
    series = CandleSeries(bars)
    window = series.settlement_window(ms("2026-12-14T01:01:10+00:00"), 24 * 60, 1)
    phone_short = scenario("SHORT", 1484.85, 1468.13, p_win=0.42)

    assert int(window.head_bar[0]) == ms(start)
    assert int(window.bars[0][0]) == ms("2026-12-14T01:02:00+00:00")
    assert ScenarioEvaluator.outcome(phone_short, window) == "take_profit"


def test_a_bar_not_closed_at_as_of_is_dropped_before_settlement():
    bars = minute_bars("2026-12-15T03:00:00+00:00", 6, {4: (106.0, 99.0)})
    series = CandleSeries(bars, as_of_ms=ms("2026-12-15T03:04:30+00:00"))

    closed = series.closed_copy(MINUTE_MS)

    assert len(closed.bars) == 4
    assert closed.dropped_unclosed == 2
    assert int(closed.bars[-1][0]) == ms("2026-12-15T03:03:00+00:00")
    window = closed.settlement_window(ms("2026-12-15T03:00:00+00:00"), 5, 1)
    assert ScenarioEvaluator.outcome(scenario("LONG", 95.0, 105.0), window) == "missing_data"


def test_window_uses_utc_alignment_and_deduplicates():
    start = ms("2026-12-15T04:00:00+00:00")
    hour = 3_600_000
    source = CandleSeries([[start + index * hour, 100.0, 101.0, 99.0, 100.0] for index in range(24)])
    deduplicated, duplicates = source.deduplicated()
    assert duplicates == 0
    assert len(deduplicated) == 24
    duplicate_series = CandleSeries(deduplicated + [deduplicated[0]])
    unique, duplicate_count = duplicate_series.deduplicated()
    assert duplicate_count == 1
    assert len(unique) == 24

    window = source.settlement_window(ms("2026-12-15T04:00:00+00:00"), 24 * 60, 60)
    assert len(window.bars) == 24
    assert window.head_required is False
    assert window.tail_required is False
    assert ScenarioEvaluator.outcome(scenario("LONG", 95.0, 105.0), window) == "expired"

    partial = CandleSeries(unique[:5])
    window = partial.settlement_window(ms("2026-12-15T04:00:00+00:00"), 24 * 60, 60)
    assert len(window.bars) == 5
    assert ScenarioEvaluator.outcome(scenario("LONG", 95.0, 105.0), window) == "missing_data"


def test_reader_parses_timezone_skips_other_symbols_and_counts_invalid_input(tmp_path):

    cycles = tmp_path / "cycles.jsonl"
    rows = [
        {
            "ts": "2026-12-15T04:03:00+01:00",
            "symbol": "BTC/USDC",
            "signal": "hold",
            "ev_diagnostics": {
                "scenarios": [
                    {"side": "LONG", "stop_loss": 95.0, "take_profit": 105.0, "p_win": 0.4, "clears_threshold": True},
                    {"side": "SIDEWAYS", "stop_loss": 1, "take_profit": 2, "p_win": 0.5},
                    {"side": "LONG", "stop_loss": "nan", "take_profit": 105.0, "p_win": 0.4},
                ]
            },
        },
        {"ts": "bad", "symbol": "BTC/USDC", "ev_diagnostics": {"scenarios": []}},
        {"ts": "2026-12-15T03:00:00Z", "symbol": "ETH/USDT", "ev_diagnostics": {"scenarios": []}},
        {"ts": "2026-12-15T05:00:00Z", "symbol": "BTC/USDC"},
        {"ts": "2026-12-15T06:00:00Z", "symbol": "BTC/USDC", "ev_diagnostics": {"scenarios": []}},
        "not-json",
    ]
    cycles.write_text("\n".join(row if isinstance(row, str) else json.dumps(row) for row in rows) + "\n", encoding="utf-8")

    parsed, symbol, stats = CycleMetricsReader.load(cycles, symbol="BTC/USDC")

    assert symbol == "BTC/USDC"
    assert len(parsed) == 1
    assert parsed[0].ts_ms == ms("2026-12-15T03:03:00+00:00")
    assert parsed[0].signal == "HOLD"
    assert [item.side for item in parsed[0].scenarios] == ["LONG"]
    assert parsed[0].scenarios[0].clears_threshold is True
    assert stats["invalid_scenarios"] == 2
    assert stats["other_symbol_rows"] == 1
    assert stats["missing_or_bad_ts"] == 1
    assert stats["rows_without_ev"] == 1
    assert stats["rows_without_usable_scenarios"] == 1
    assert stats["invalid_json"] == 1

    with pytest.raises(ValueError, match="pass --symbol"):
        CycleMetricsReader.load(cycles)


def test_report_aggregates_calibration_resolved_only_and_splits_hold_by_threshold(tmp_path):

    cycles = tmp_path.parent / "report-cycles.jsonl"
    write_cycles(cycles, ROWS)
    rows, symbol, stats = CycleMetricsReader.load(cycles, symbol="BTC/USDC")
    series = CandleSeries(
        minute_bars(
            "2026-12-15T03:00:00+00:00",
            24 * 60 + 2 * 60 + 5,
            {60: (106.0, 99.0)},
        )
    )
    report = EvOutcomeReport(rows, series, symbol, "1h", stats, invalid_bars=0)

    data = report.data()
    assert data["settlement_timeframe"] == "1m"
    long_24h = data["tables"]["all"]["LONG"]["24h_godz"]
    assert long_24h["analyses"] == 2
    assert long_24h["scenarios"] == 2
    assert long_24h["resolved"] == 1
    assert long_24h["take_profit"] == 1
    assert long_24h["stop_loss"] == 0
    assert long_24h["expired"] == 1
    assert long_24h["missing_data"] == 0
    assert long_24h["unresolved"] == 1
    assert long_24h["mean_p_win"] == pytest.approx(0.4)
    assert long_24h["tp_rate"] == pytest.approx(1.0)
    assert long_24h["brier"] == pytest.approx(0.36)

    short_24h = data["tables"]["all"]["SHORT"]["24h_godz"]
    assert short_24h["analyses"] == 1
    assert short_24h["stop_loss"] == 1
    assert short_24h["mean_p_win"] == pytest.approx(0.6)
    assert short_24h["tp_rate"] == pytest.approx(0.0)
    assert short_24h["brier"] == pytest.approx(0.36)

    assert data["tables"]["all"]["LONG"]["3d_godz"]["take_profit"] == 1
    assert data["tables"]["all"]["LONG"]["3d_godz"]["missing_data"] == 1
    assert data["tables"]["all"]["LONG"]["7d_godz"]["take_profit"] == 1
    assert data["tables"]["all"]["LONG"]["7d_godz"]["missing_data"] == 1
    assert data["tables"]["all"]["LONG"]["7d_godz"]["expired"] == 0
    assert data["tables"]["hold_clears"]["LONG"]["24h_godz"]["scenarios"] == 1
    assert data["tables"]["hold_clears"]["LONG"]["24h_godz"]["take_profit"] == 1
    assert data["tables"]["hold_clears"]["SHORT"]["24h_godz"]["scenarios"] == 0
    assert data["tables"]["hold_not_clears"]["LONG"]["24h_godz"]["expired"] == 1
    assert data["tables"]["hold_not_clears"]["SHORT"]["24h_godz"]["stop_loss"] == 1

    markdown = report.markdown()
    assert "BTC/USDC 1h" in markdown
    assert "rozliczenie 1m" in markdown
    assert "HOLD: scenariusz przekraczał próg netto" in markdown
    assert "Pominięte:" in markdown
    assert "| LONG | 24h_godz | 2 | 2 | 1 | 0 | 1 | 0 | 40.0% | 100.0% | 0.360 |" in markdown


def test_frozen_snapshot_gives_identical_report_and_cli_outputs(tmp_path, capsys):

    cycles = tmp_path / "cycles.jsonl"
    snapshot = tmp_path / "candles.json"
    write_cycles(cycles, ROWS)
    series = CandleSeries(
        minute_bars(
            "2026-12-15T03:00:00+00:00",
            24 * 60 + 2 * 60 + 5,
            {60: (106.0, 99.0)},
        )
    )
    series.save_snapshot(snapshot, "BTC/USDC", "1m", "test")
    out_one = tmp_path / "one.md"
    out_two = tmp_path / "two.md"
    json_one = tmp_path / "one.json"
    json_two = tmp_path / "two.json"

    first = main([
        "--cycles", str(cycles), "--symbol", "BTC/USDC", "--timeframe", "1h",
        "--candles", str(snapshot), "--out", str(out_one), "--json-out", str(json_one),
    ])
    second = main([
        "--cycles", str(cycles), "--symbol", "BTC/USDC", "--timeframe", "1h",
        "--candles", str(snapshot), "--out", str(out_two), "--json-out", str(json_two),
    ])

    assert first == 0
    assert second == 0
    assert out_one.read_bytes() == out_two.read_bytes()
    assert json_one.read_bytes() == json_two.read_bytes()
    payload = json.loads(json_one.read_text(encoding="utf-8"))
    assert payload["ignored_duplicate_bars"] == 0
    assert payload["evaluated_scenarios"] == 3
    assert payload["settlement_timeframe"] == "1m"
    assert payload["as_of"]
    assert capsys.readouterr().out == ""

    with pytest.raises(ValueError, match="snapshot symbol"):
        CandleSeries.load_snapshot(snapshot, "ETH/USDT", "1m")


def test_snapshot_without_as_of_is_refused_and_old_snapshots_are_not_trusted(tmp_path):
    snapshot = tmp_path / "candles.json"
    payload = {
        "symbol": "BTC/USDC",
        "timeframe": "1m",
        "source": "test",
        "bars": minute_bars("2026-12-15T03:00:00+00:00", 5),
    }
    snapshot.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="no as_of"):
        CandleSeries.load_snapshot(snapshot, "BTC/USDC", "1m")

    raw = minute_bars("2026-12-15T03:00:00+00:00", 6, {4: (106.0, 99.0)})
    payload["as_of"] = "2026-12-15T03:04:30+00:00"
    payload["bars"] = raw
    snapshot.write_text(json.dumps(payload), encoding="utf-8")
    loaded, invalid = CandleSeries.load_snapshot(snapshot, "BTC/USDC", "1m")
    assert invalid == 0
    assert loaded.dropped_unclosed == 2
    assert len(loaded.bars) == 4
