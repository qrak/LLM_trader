from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar
from unittest.mock import patch

from src.config import loader
from src.config.loader import Config
from src.config.markets import MarketSpec
from src.config.settings_editor import SettingsEditor
from src.dashboard.console_buffer import ConsoleBuffer
from src.dashboard.portfolio import PortfolioProjection
from src.dashboard.routers.console import ConsoleRouter
from src.dashboard.routers.settings import (
    ConfigUpdateRequest,
    MarketUpdate,
    SettingsRouter,
)
from src.dashboard.server import DashboardServer
from src.dashboard.stream import DashboardStream

ROOT = Path(__file__).resolve().parents[2]
TRADING = """[general]
crypto_pairs = {pairs}
timeframes = {frames}
{extra}
candle_limit = 999
ai_chart_candle_limit = 125
market_type = spot

[risk_management]
stop_loss_check_interval = 15m
take_profit_check_interval = 15m

[exchanges]
supported = binance,kucoin

[executor_api]
enabled = {executor}

[ai_providers]
provider = googleai

[model_config]
max_tokens = 1000
google_max_tokens = 1000
"""


def write_config(tmp_path: Path, *, pairs: str = "BTC/USDC", frames: str = "4h", extra: str = "", executor: str = "false") -> Path:
    path = tmp_path / "trading.ini"
    path.write_text(TRADING.format(pairs=pairs, frames=frames, extra=extra, executor=executor), encoding="utf-8")
    return path


def editor_for(path: Path) -> SettingsEditor:
    return SettingsEditor(
        config_paths=[path],
        keys_path=path.parent / "keys.env",
        keys_example_path=path.parent / "keys.env.example",
    )


class LocalRequest:
    client: ClassVar[SimpleNamespace] = SimpleNamespace(host="127.0.0.1")
    headers: ClassVar[dict[str, str]] = {"host": "127.0.0.1:8000"}


def panel_for(profile: str = "default") -> SimpleNamespace:
    market = MarketSpec("BTC/USDC", "4h", "binance", "default", profile)
    config = SimpleNamespace(
        CRYPTO_PAIR="BTC/USDC",
        TIMEFRAME="4h",
        PROVIDER="googleai",
        MARKET=market,
        STRATEGY_PROFILE=profile,
        TIMEFRAME_MINUTES=240,
        MARKET_TYPE="spot",
        EXCHANGE_SANDBOX=False,
        TRANSACTION_FEE_PERCENT=0.00075,
        DEMO_QUOTE_CAPITAL=10000.0,
    )
    return SimpleNamespace(
        market_id=market.market_id("spot", False),
        config=config,
        dashboard_state=SimpleNamespace(next_check_utc=None, current_price=None),
        persistence=None,
        analysis_engine=None,
    )


def test_markets_payload_exposes_profile_and_label():
    server = object.__new__(DashboardServer)
    server.markets = [panel_for("default"), panel_for("classic")]
    payload = server._markets_payload()
    rows = payload["markets"]
    assert [row["strategy_profile"] for row in rows] == ["default", "classic"]
    assert rows[0]["label"] == "BTC/USDC 4h @ binance"
    assert rows[1]["label"] == "BTC/USDC 4h @ binance [classic]"
    assert rows[0]["market_id"] != rows[1]["market_id"]


def test_stream_bootstrap_exposes_profile_and_label():
    panels = [panel_for("default"), panel_for("classic")]
    stream = DashboardStream(panels, {}, SimpleNamespace(), SimpleNamespace())
    client = SimpleNamespace(tab="trading", market_id=panels[0].market_id, frame="4h")
    bootstrap = stream._build_bootstrap(client)
    rows = bootstrap["markets"]
    assert [(row["strategy_profile"], row["label"]) for row in rows] == [
        ("default", "BTC/USDC 4h @ binance"),
        ("classic", "BTC/USDC 4h @ binance [classic]"),
    ]


def test_portfolio_rows_carry_profile_with_default_fallback():
    report = {
        "account": {"initial_capital": 1000.0, "current_capital": 1000.0, "allocated_quote": 0.0},
        "stats": {},
        "pairs": [
            {"market_id": "a", "pair": "BTC/USDC", "timeframe": "4h", "exchange": "binance", "provider": "googleai", "profile": "classic", "trades": 0},
            {"market_id": "b", "pair": "BTC/USDC", "timeframe": "4h", "exchange": "binance", "provider": "googleai", "trades": 0},
            {"market_id": "c", "pair": "ETH/USDC", "timeframe": "1h", "exchange": "binance", "provider": "googleai", "trades": 0},
        ],
    }
    data = PortfolioProjection({}).build(report, {}, None, {"c": "minimal"})
    assert [row["strategy_profile"] for row in data["markets"]] == ["classic", "default", "minimal"]


async def test_console_history_default_and_named_profiles_are_separated():
    panels = [panel_for("default"), panel_for("classic")]
    server = object.__new__(DashboardServer)
    server.markets = panels
    labels = server._console_market_labels()
    default_id = panels[0].market_id
    classic_id = panels[1].market_id
    assert labels == {
        default_id: "BTC/USDC 4h",
        classic_id: "BTC/USDC 4h [classic]",
    }
    buffer = ConsoleBuffer()
    day = "2026_12_27"
    lines = [
        "[BTC/USDC 4h] default cycle",
        "[BTC/USDC 4h [classic]] classic cycle",
        "[system] engine started",
        "untagged archive line",
    ]
    await buffer.seed({day: lines})
    router = ConsoleRouter(
        buffer=buffer,
        log_stream_handler=SimpleNamespace(),
        logger=SimpleNamespace(),
        connection_manager=SimpleNamespace(),
        market_labels=labels,
    )
    assert router._page_payload(day, default_id)["lines"] == [lines[0], lines[2]]
    assert router._page_payload(day, classic_id)["lines"] == [lines[1], lines[2]]
    assert router._page_payload(day)["lines"] == lines
    default_days = router._pages_payload(default_id)["days"]
    assert [(item["date"], item["lines"]) for item in default_days] == [(day, 2)]
    classic_days = router._pages_payload(classic_id)["days"]
    assert [(item["date"], item["lines"]) for item in classic_days] == [(day, 2)]


def test_settings_config_exposes_profiles_and_saves_them(tmp_path):
    path = write_config(tmp_path, extra="pair_exchanges = binance")
    editor = editor_for(path)
    first = editor.read_config()
    assert first["markets"][0]["strategy_profile"] == "default"
    assert first["market_options"]["strategy_profiles"] == [
        "default", "classic", "current", "minimal+", "minimal",
    ]
    row = dict(first["markets"][0])
    row["strategy_profile"] = "classic"
    with patch.object(loader, "KEYS_ENV_PATH", tmp_path / "keys.env"):
        result = editor.update_config(first["etag"], [], [row])
        assert result["markets"][0]["strategy_profile"] == "classic"
        second = editor.read_config()
        assert second["markets"][0]["strategy_profile"] == "classic"
        config = Config(config_paths=[path])
        assert config.STRATEGY_PROFILE == "classic"
        assert config.MARKET.market_id("spot", False) == MarketSpec(
            "BTC/USDC", "4h", "binance", "default", "classic"
        ).market_id("spot", False)
        again = editor.update_config(second["etag"], [], [dict(second["markets"][0])])
        assert again["markets"][0]["strategy_profile"] == "classic"
        generic = editor.update_config(again["etag"], [{"section": "general", "key": "candle_limit", "value": "500"}], None)
        assert generic["restart_required"] is True
        assert editor.read_config()["markets"][0]["strategy_profile"] == "classic"


async def test_settings_router_saves_profile_and_rejects_unknown(tmp_path):
    path = write_config(tmp_path)
    editor = editor_for(path)
    router = SettingsRouter(logger=None, settings_editor=editor)
    first = editor.read_config()
    body = ConfigUpdateRequest(
        etag=first["etag"],
        updates=[],
        markets=[MarketUpdate(pair="BTC/USDC", timeframe="4h", exchange="binance", provider="default", strategy_profile="classic")],
    )
    with patch.object(loader, "KEYS_ENV_PATH", tmp_path / "keys.env"):
        saved = await router.update_config(body, LocalRequest())
    assert saved["markets"][0]["strategy_profile"] == "classic"
    bad = ConfigUpdateRequest(
        etag=saved["etag"],
        updates=[],
        markets=[MarketUpdate(pair="BTC/USDC", timeframe="4h", exchange="binance", provider="default", strategy_profile="nope")],
    )
    with patch.object(loader, "KEYS_ENV_PATH", tmp_path / "keys.env"):
        response = await router.update_config(bad, LocalRequest())
    assert response.status_code == 422
    assert b"strategy_profile" in response.body


async def test_settings_router_rejects_named_profile_when_executor_enabled(tmp_path):
    path = write_config(tmp_path, executor="true")
    editor = editor_for(path)
    router = SettingsRouter(logger=None, settings_editor=editor)
    before = path.read_text(encoding="utf-8")
    first = editor.read_config()
    body = ConfigUpdateRequest(
        etag=first["etag"],
        updates=[],
        markets=[MarketUpdate(pair="BTC/USDC", timeframe="4h", exchange="binance", provider="default", strategy_profile="classic")],
    )
    with patch.object(loader, "KEYS_ENV_PATH", tmp_path / "keys.env"):
        response = await router.update_config(body, LocalRequest())
    assert response.status_code == 422
    assert b"paper" in response.body
    assert path.read_text(encoding="utf-8") == before


def test_dashboard_assets_wire_profile_select_labels_and_cache_busters():
    admin_js = (ROOT / "src/dashboard/static/admin/admin.js").read_text(encoding="utf-8")
    admin_html = (ROOT / "src/dashboard/static/admin/index.html").read_text(encoding="utf-8")
    panel_js = (ROOT / "src/dashboard/static/modules/portfolio_panel.js").read_text(encoding="utf-8")
    main_js = (ROOT / "src/dashboard/static/main.js").read_text(encoding="utf-8")
    index_html = (ROOT / "src/dashboard/static/index.html").read_text(encoding="utf-8")
    assert "strategy_profile" in admin_js
    assert "strategy_profiles" in admin_js
    assert "paper only" in admin_js
    assert "<th scope=\"col\">Profil</th>" in admin_html
    assert "admin.js?v=11" in admin_html
    assert "marketLabel(row)" in panel_js
    assert "strategy_profile" in panel_js
    match = next(line for line in main_js.splitlines() if "portfolio_panel.js?v=" in line)
    version = match.split("portfolio_panel.js?v=")[1].split("'")[0]
    assert "main.js?v=" in index_html
    assert f"portfolio_panel.js?v={version}" in main_js


def test_dashboard_labels_model_spend_as_session_global_and_avoids_duplicate_profile():
    panel_js = (ROOT / "src/dashboard/static/modules/portfolio_panel.js").read_text(encoding="utf-8")
    stats_js = (ROOT / "src/dashboard/static/modules/statistics_panel.js").read_text(encoding="utf-8")
    header = panel_js.split("function renderSelectedHeader", 1)[1].split("function renderPortfolio", 1)[0]
    assert "marketLabel(row)" in header
    assert "marketProfile" not in header
    assert "['Model spend (session)', formatCost(cost), 'all markets · all providers']" in stats_js
