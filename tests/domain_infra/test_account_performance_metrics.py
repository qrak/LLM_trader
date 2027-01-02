from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STATS_JS = ROOT / "src/dashboard/static/modules/statistics_panel.js"
MAIN_JS = ROOT / "src/dashboard/static/main.js"
INDEX_HTML = ROOT / "src/dashboard/static/index.html"


def test_account_metrics_format_full_history_fields():
    source = STATS_JS.read_text(encoding="utf-8")

    for field in (
        "stats.equity_peak",
        "stats.best_trade_usd",
        "stats.worst_trade_usd",
        "stats.avg_trade_usd",
        "stats.avg_trade_duration_seconds",
        "stats.first_entry_at",
        "stats.last_exit_at",
        "stats.trading_span_seconds",
        "stats.exposure_pct",
        "stats.total_trades",
        "stats.winning_trades",
        "stats.losing_trades",
        "stats.win_rate",
        "stats.profit_factor",
        "stats.avg_drawdown_pct",
        "stats.max_drawdown_pct",
        "stats.sharpe_ratio",
        "stats.sortino_ratio",
    ):
        assert field in source, field

    for label in ("Start", "End", "Duration", "Exposure time", "Final equity", "Equity peak",
                  "Return", "Trades", "Win rate", "Best trade", "Worst trade", "Avg trade",
                  "Avg duration", "Max drawdown", "Avg drawdown", "Sharpe", "Sortino"):
        assert label in source, label


def test_account_metrics_do_not_invent_unsupported_metrics():
    source = STATS_JS.read_text(encoding="utf-8")

    for unsupported in ("Calmar", "Buy & Hold", "Buy&Hold", "Multiplier", "multiplier", "annualiz", "Annualiz"):
        assert unsupported not in source


def test_account_metrics_handle_old_server_missing_fields():
    source = STATS_JS.read_text(encoding="utf-8")

    assert "function finite(value)" in source
    assert "if (!finite(seconds) || Number(seconds) < 0) return '—';" in source
    assert "return finite(value) ? `${Number(value).toFixed(digits)}%` : '—';" in source
    assert "return finite(value) ? Number(value).toFixed(2) : '—';" in source
    assert "return `${rounded > 0 ? '+' : '−'}${usd.format(Math.abs(rounded))}`;" in source
    assert "finite(stats.equity_peak) ? usd.format(Number(stats.equity_peak)) : '—'" in source
    assert "tradeAmountRow('Best trade', stats.best_trade_usd, stats.best_trade_pct, closed)" in source
    assert "tradeAmountRow('Worst trade', stats.worst_trade_usd, stats.worst_trade_pct, closed)" in source
    assert "tradeAmountRow('Avg trade', stats.avg_trade_usd, stats.avg_trade_pct, closed)" in source


def test_account_metrics_use_full_trade_count_not_recent_payload():
    source = STATS_JS.read_text(encoding="utf-8")

    assert "renderTrades(report.trades || [], stats.total_trades)" in source
    assert "const total = Number.isFinite(Number(totalClosed)) && Number(totalClosed) >= trades.length ? Number(totalClosed) : trades.length;" in source
    assert "Latest ${shown.length} of ${total}" in source
    assert ".slice(0, 10)" in source


def test_account_metrics_rows_are_labeled_for_phones():
    source = STATS_JS.read_text(encoding="utf-8")

    assert 'data-label="Metric"' in source
    assert 'data-label="Value"' in source
    assert 'data-label="Note"' in source


def test_statistics_panel_cache_busters_are_consistent():
    stats_line = next(line for line in MAIN_JS.read_text(encoding="utf-8").splitlines()
                      if "statistics_panel.js?v=" in line)
    version = stats_line.split("statistics_panel.js?v=")[1].split("'")[0]
    assert f"statistics_panel.js?v={version}" in MAIN_JS.read_text(encoding="utf-8")
    assert "main.js?v=" in INDEX_HTML.read_text(encoding="utf-8")
