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


def ms(value: str) -> int:

    return int(datetime.fromisoformat(value).astimezone(timezone.utc).timestamp() * 1000)


def flat_bars(start_utc: str, count: int, spike_index: int | None = None) -> list[list[float]]:

    start = ms(start_utc)
    hour = 3_600_000
    bars = []
    for index in range(count):
        high, low = (106.0, 96.0) if index == spike_index else (101.0, 99.0)
        bars.append([start + index * hour, 100.0, high, low, 100.0])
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


@pytest.mark.parametrize(
    ("has_gap", "covers_horizon", "bars", "expected"),
    [
        pytest.param(False, True, [[0, 100.0, 101.0, 99.0, 100.0]], "expired", id="full-horizon-no-hit"),
        pytest.param(True, True, [[0, 100.0, 101.0, 99.0, 100.0]], "missing_data", id="gap-blocks-certainty"),
        pytest.param(False, False, [[0, 100.0, 101.0, 99.0, 100.0]], "missing_data", id="incomplete-coverage"),
        pytest.param(False, False, [], "missing_data", id="no-bars"),
        pytest.param(True, False, [[0, 100.0, 106.0, 99.0, 100.0]], "take_profit", id="resolved-before-gap"),
    ],
)
def test_unresolved_scenarios_are_not_counted_as_failures(has_gap, covers_horizon, bars, expected):

    assert ScenarioEvaluator.outcome(scenario("LONG", 95.0, 105.0), bars, has_gap, covers_horizon) == expected


def test_window_uses_utc_alignment_deduplicates_and_reports_gap_and_coverage():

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

    bars, has_gap, covers_horizon = source.window(ms("2026-12-15T03:03:00+00:00"), 24 * 60, 60)
    assert len(bars) == 24
    assert has_gap is False
    assert covers_horizon is True

    partial = CandleSeries(unique[:5])
    bars, has_gap, covers_horizon = partial.window(ms("2026-12-15T03:03:00+00:00"), 24 * 60, 60)
    assert len(bars) == 5
    assert has_gap is True
    assert covers_horizon is False

    gapped = CandleSeries(unique[:4] + unique[5:])
    bars, has_gap, covers_horizon = gapped.window(ms("2026-12-15T03:03:00+00:00"), 24 * 60, 60)
    assert len(bars) == 23
    assert has_gap is True
    assert covers_horizon is True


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
    series = CandleSeries(flat_bars("2026-12-15T04:00:00+00:00", 33, spike_index=0))
    report = EvOutcomeReport(rows, series, symbol, "1h", stats, invalid_bars=0)

    data = report.data()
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

    assert data["tables"]["all"]["LONG"]["7d_godz"]["missing_data"] == 1
    assert data["tables"]["all"]["LONG"]["7d_godz"]["expired"] == 0
    assert data["tables"]["hold_clears"]["LONG"]["24h_godz"]["scenarios"] == 1
    assert data["tables"]["hold_clears"]["LONG"]["24h_godz"]["take_profit"] == 1
    assert data["tables"]["hold_clears"]["SHORT"]["24h_godz"]["scenarios"] == 0
    assert data["tables"]["hold_not_clears"]["LONG"]["24h_godz"]["expired"] == 1
    assert data["tables"]["hold_not_clears"]["SHORT"]["24h_godz"]["stop_loss"] == 1

    markdown = report.markdown()
    assert "BTC/USDC 1h" in markdown
    assert "HOLD: scenariusz przekraczał próg netto" in markdown
    assert "Pominięte:" in markdown
    assert "| LONG | 24h_godz | 2 | 2 | 1 | 0 | 1 | 0 | 40.0% | 100.0% | 0.360 |" in markdown


def test_frozen_snapshot_gives_identical_report_and_cli_outputs(tmp_path, capsys):

    cycles = tmp_path / "cycles.jsonl"
    snapshot = tmp_path / "candles.json"
    write_cycles(cycles, ROWS)
    series = CandleSeries(flat_bars("2026-12-15T04:00:00+00:00", 33, spike_index=0))
    series.save_snapshot(snapshot, "BTC/USDC", "1h", "test")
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
    assert capsys.readouterr().out == ""

    with pytest.raises(ValueError, match="snapshot symbol"):
        CandleSeries.load_snapshot(snapshot, "ETH/USDT", "1h")
