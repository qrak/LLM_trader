
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from src.config.settings_editor import SettingsError
from src.dashboard.dashboard_state import DashboardState
from src.dashboard.market_panel import MarketPanel
from src.dashboard.routers.ws_router import ConnectionManager
from src.dashboard.server import DashboardServer
from src.managers.persistence_manager import PersistenceManager
from src.trading.account import TradingAccountService
from src.trading.data_models import TradeDecision
from tests.conftest import make_config, make_position

STATIC_DIR = Path(__file__).resolve().parents[2] / "src" / "dashboard" / "static"
NO_STORE = ("no-store, no-cache, must-revalidate, proxy-revalidate", "no-store")
ID_A = "a" * 64
ID_B = "b" * 64
UNKNOWN_ID = "c" * 64


class _ModelManager:
    def __init__(self, model: str) -> None:
        self.model = model
        self.calls: list[tuple[object, object]] = []

    def describe_provider_and_model(self, provider, model):
        self.calls.append((provider, model))
        return "provider", self.model


class _Engine:
    def __init__(self, model: str) -> None:
        self.rag_engine = None
        self.model_manager = _ModelManager(model)


class _Persistence:
    def __init__(self, position=None) -> None:
        self.position = position
        self.loads = 0

    def load_position(self):
        self.loads += 1
        return self.position

    def load_trade_history(self):
        return []


class _CostStorage:
    PROVIDERS = ("openrouter", "google", "deepseek", "opencode", "commandcode", "meta", "custom")

    def get_provider_costs(self, provider: str):
        return SimpleNamespace(total_cost=0.004 if provider == "commandcode" else 0.0)


def _config(data_dir: Path, **overrides):
    config = make_config(DATA_DIR=str(data_dir), DEMO_QUOTE_CAPITAL=10000.0, **overrides)
    config.MARKET = SimpleNamespace(exchange=overrides.get("EXCHANGE", "binance"))
    return config


def _panel(market_id: str, config, *, position=None, model="model-x", state=None, account=None):
    panel_state = state or DashboardState(connection_manager=ConnectionManager())
    return MarketPanel(
        market_id=market_id,
        config=config,
        brain_service=None,
        vector_memory=MagicMock(),
        analysis_engine=_Engine(model),
        persistence=_Persistence(position),
        post_mortem_repo=None,
        dashboard_state=panel_state,
        account=account,
    )


def _server(tmp_path: Path, panels: list[MarketPanel], *, exchange_manager=None) -> DashboardServer:
    return DashboardServer(
        markets=panels,
        config=_config(tmp_path / "process"),
        logger=MagicMock(),
        unified_parser=MagicMock(),
        exchange_manager=exchange_manager or MagicMock(),
        cost_storage=_CostStorage(),
    )


def _two_markets(tmp_path: Path) -> tuple[DashboardServer, MarketPanel, MarketPanel]:
    position_a = make_position(symbol="BTC/USDC", direction="LONG", entry_price=50000.0, size=0.01)
    position_b = make_position(symbol="ETH/USDC", direction="SHORT", entry_price=3000.0, size=1.5)
    config_a = _config(
        tmp_path / "a", CRYPTO_PAIR="BTC/USDC", TIMEFRAME="4h", PROVIDER="googleai", EXCHANGE="binance"
    )
    config_b = _config(
        tmp_path / "b", CRYPTO_PAIR="ETH/USDC", TIMEFRAME="1h", PROVIDER="deepseek", EXCHANGE="kucoin"
    )
    panel_a = _panel(ID_A, config_a, position=position_a, model="model-a")
    panel_b = _panel(ID_B, config_b, position=position_b, model="model-b")
    panel_a.dashboard_state.current_price = 51000.0
    panel_b.dashboard_state.current_price = 3100.0
    panel_a.dashboard_state.next_check_utc = datetime(2026, 12, 18, 10, 0, tzinfo=timezone.utc)
    panel_b.dashboard_state.next_check_utc = datetime(2026, 12, 18, 11, 0, tzinfo=timezone.utc)
    return _server(tmp_path, [panel_a, panel_b]), panel_a, panel_b


def test_single_market_keeps_unprefixed_paths_and_lists_one_row(tmp_path):
    panel = _panel(
        ID_A,
        _config(tmp_path, CRYPTO_PAIR="BTC/USDC", TIMEFRAME="4h", PROVIDER="googleai"),
        position=make_position(symbol="BTC/USDC"),
        model="model-a",
    )
    panel.dashboard_state.current_price = 123.0
    server = _server(tmp_path, [panel])
    with TestClient(server.app) as client:
        position = client.get("/api/brain/position")
        assert position.status_code == 200
        assert position.json()["symbol"] == "BTC/USDC"
        assert client.get("/api/monitor/health").status_code == 200
        assert client.get("/api/status/state").status_code == 200
        response = client.get("/api/markets")
    assert response.status_code == 200
    assert response.headers["Cache-Control"] == NO_STORE[0]
    assert response.headers["CDN-Cache-Control"] == NO_STORE[1]
    assert "ETag" not in response.headers
    payload = response.json()
    assert payload["multi"] is False
    assert payload["markets"] == [{
        "market_id": ID_A,
        "pair": "BTC/USDC",
        "timeframe": "4h",
        "exchange": "binance",
        "provider": "googleai",
        "model": "model-a",
        "next_check_utc": None,
        "current_price": 123.0,
        "position": {"side": "LONG", "entry_price": 50000.0, "size": 0.01},
        "analyses_per_day": 6.0,
        "path_prefix": "",
    }]


def test_two_markets_serve_isolated_positions_and_market_rows(tmp_path):
    server, _, _ = _two_markets(tmp_path)
    with TestClient(server.app) as client:
        first = client.get(f"/m/{ID_A}/api/brain/position")
        second = client.get(f"/m/{ID_B}/api/brain/position")
        assert first.status_code == 200 and second.status_code == 200
        assert first.json()["symbol"] == "BTC/USDC"
        assert first.json()["direction"] == "LONG"
        assert second.json()["symbol"] == "ETH/USDC"
        assert second.json()["direction"] == "SHORT"
        assert first.json()["entry_price"] != second.json()["entry_price"]
        markets = client.get("/api/markets")
        assert markets.status_code == 200
        assert markets.headers["Cache-Control"] == NO_STORE[0]
        payload = markets.json()
        assert payload["multi"] is True
        assert [row["market_id"] for row in payload["markets"]] == [ID_A, ID_B]
        assert [row["path_prefix"] for row in payload["markets"]] == [f"/m/{ID_A}", f"/m/{ID_B}"]
        first_row, second_row = payload["markets"]
        assert first_row["pair"] == "BTC/USDC" and second_row["pair"] == "ETH/USDC"
        assert first_row["timeframe"] == "4h" and second_row["timeframe"] == "1h"
        assert first_row["exchange"] == "binance" and second_row["exchange"] == "kucoin"
        assert first_row["provider"] == "googleai" and second_row["provider"] == "deepseek"
        assert first_row["model"] == "model-a" and second_row["model"] == "model-b"
        assert first_row["analyses_per_day"] == 6.0 and second_row["analyses_per_day"] == 24.0
        assert first_row["current_price"] == 51000.0 and second_row["current_price"] == 3100.0
        assert first_row["position"] == {"side": "LONG", "entry_price": 50000.0, "size": 0.01}
        assert second_row["position"] == {"side": "SHORT", "entry_price": 3000.0, "size": 1.5}
        assert first_row["next_check_utc"] == "2026-12-18T10:00:00+00:00"
        assert second_row["next_check_utc"] == "2026-12-18T11:00:00+00:00"
        assert str(tmp_path) not in markets.text
        assert first_row["model"] != second_row["model"]
    assert server.markets[0].analysis_engine.model_manager.calls == [(None, None)]


def test_unprefixed_market_routes_require_a_market_when_multi(tmp_path):
    server, _, _ = _two_markets(tmp_path)
    with TestClient(server.app) as client:
        for path in (
            "/api/brain/position",
            "/api/brain/status",
            "/api/brain",
            "/api/monitor/health",
            "/api/performance/stats",
            "/api/status/state",
            "/api/status/countdown",
        ):
            response = client.get(path)
            assert response.status_code == 400, path
            assert response.json() == {"detail": "market required", "markets": [ID_A, ID_B]}
        assert client.get("/api/markets").status_code == 200
        assert client.get("/api/settings/status").status_code == 200
        assert client.get("/api/monitor/health").status_code == 400
        assert client.get(f"/m/{ID_A}/api/monitor/health").status_code == 200
        assert client.get(f"/m/{ID_B}/api/status/state").status_code == 200


def test_multi_market_server_never_reads_single_market_process_config(tmp_path):
    class _ProcessConfig:
        DASHBOARD_ENABLE_CORS = False
        DASHBOARD_CORS_ORIGINS = ()
        LOG_DIR = str(tmp_path / "logs")

        @property
        def CRYPTO_PAIR(self):
            raise RuntimeError("process config is not bound to a market")

        @property
        def TIMEFRAME(self):
            raise RuntimeError("process config is not bound to a market")

        @property
        def PROVIDER(self):
            raise RuntimeError("process config is not bound to a market")

    config_a = _config(
        tmp_path / "a", CRYPTO_PAIR="BTC/USDC", TIMEFRAME="4h", PROVIDER="googleai", EXCHANGE="binance"
    )
    config_b = _config(
        tmp_path / "b", CRYPTO_PAIR="ETH/USDC", TIMEFRAME="1h", PROVIDER="deepseek", EXCHANGE="kucoin"
    )
    server = DashboardServer(
        markets=[
            _panel(ID_A, config_a, position=make_position(symbol="BTC/USDC")),
            _panel(ID_B, config_b, position=make_position(symbol="ETH/USDC")),
        ],
        config=_ProcessConfig(),
        logger=MagicMock(),
        unified_parser=MagicMock(),
        exchange_manager=MagicMock(),
        cost_storage=_CostStorage(),
    )
    with TestClient(server.app) as client:
        markets = client.get("/api/markets")
        assert markets.status_code == 200
        assert markets.json()["multi"] is True
        assert [row["pair"] for row in markets.json()["markets"]] == ["BTC/USDC", "ETH/USDC"]
        assert client.get(f"/m/{ID_A}/api/brain/position").status_code == 200
        assert client.get(f"/m/{ID_B}/api/status/state").status_code == 200


def test_unknown_market_prefix_is_not_found(tmp_path):
    server, _, _ = _two_markets(tmp_path)
    with TestClient(server.app) as client:
        assert client.get(f"/m/{UNKNOWN_ID}/api/brain/position").status_code == 404
        assert client.get(f"/m/{UNKNOWN_ID}/api/markets").status_code == 404
        assert client.get(f"/m/{ID_A.upper()}/api/brain/position").status_code == 404
        assert client.get("/m/short/api/brain/position").status_code == 404


def test_prefixed_api_paths_keep_the_unprefixed_cache_and_heavy_policies(tmp_path):
    server, _, _ = _two_markets(tmp_path)
    with TestClient(server.app) as client:
        position = client.get(f"/m/{ID_A}/api/brain/position")
        unprefixed_policy = DashboardServer._api_cache_policies("/api/brain/position", {})
        assert position.headers["Cache-Control"] == unprefixed_policy[0] == NO_STORE[0]
        assert position.headers["CDN-Cache-Control"] == unprefixed_policy[1] == NO_STORE[1]
        assert "ETag" not in position.headers
        rules = client.get(f"/m/{ID_A}/api/brain/rules")
        assert rules.headers["Cache-Control"] == "public, max-age=15"
        price = DashboardServer._api_cache_policies(f"/m/{ID_A}/api/performance/price", {})
        assert price == DashboardServer._api_cache_policies("/api/performance/price", {})
        vectors = DashboardServer._api_cache_policies(f"/m/{ID_A}/api/brain/vectors", {"query": "btc"})
        assert vectors == NO_STORE
        assert DashboardServer._is_heavy_path(f"/m/{ID_A}/api/brain/status") is True
        assert DashboardServer._is_heavy_path(f"/m/{ID_A}/api/market/health") is False
        assert DashboardServer._normalized_path(f"/m/{ID_A}/api/brain/status") == "/api/brain/status"
        assert DashboardServer._normalized_path("/api/brain/status") == "/api/brain/status"
        assert DashboardServer._api_cache_policies("/api/markets", {}) == NO_STORE


def test_websocket_snapshots_are_isolated_per_market(tmp_path):
    server, panel_a, panel_b = _two_markets(tmp_path)
    with (
        TestClient(server.app) as client,
        client.websocket_connect(f"/m/{ID_A}/ws") as socket_a,
        client.websocket_connect(f"/m/{ID_B}/ws") as socket_b,
    ):
        snapshot_a = socket_a.receive_json()
        snapshot_b = socket_b.receive_json()
        assert snapshot_a["type"] == "snapshot"
        assert snapshot_b["type"] == "snapshot"
        assert snapshot_a["data"]["position"]["symbol"] == "BTC/USDC"
        assert snapshot_b["data"]["position"]["symbol"] == "ETH/USDC"
        assert snapshot_a["data"]["countdown"]["next_check_utc"] == "2026-12-18T10:00:00+00:00"
        assert snapshot_b["data"]["countdown"]["next_check_utc"] == "2026-12-18T11:00:00+00:00"
        client.portal.call(
            panel_a.dashboard_state.broadcast,
            {"type": "price", "data": {"current_price": 111.0, "at": "now"}},
        )
        assert socket_a.receive_json() == {"type": "price", "data": {"current_price": 111.0, "at": "now"}}
        client.portal.call(
            panel_b.dashboard_state.broadcast,
            {"type": "price", "data": {"current_price": 222.0, "at": "now"}},
        )
        assert socket_b.receive_json() == {"type": "price", "data": {"current_price": 222.0, "at": "now"}}
    assert panel_a.dashboard_state.connection_manager is not panel_b.dashboard_state.connection_manager


def test_unprefixed_websocket_is_rejected_when_multi(tmp_path):
    server, _, _ = _two_markets(tmp_path)
    with TestClient(server.app) as client:
        try:
            with client.websocket_connect("/ws"):
                raise AssertionError("websocket should be rejected")
        except Exception as error:  # noqa: BLE001
            assert "market required" in str(error) or getattr(error, "code", None) == 1008


def test_monitor_routes_share_global_cost_storage(tmp_path):
    server, panel_a, panel_b = _two_markets(tmp_path)
    assert panel_a.dashboard_state is not panel_b.dashboard_state
    with TestClient(server.app) as client:
        first = client.get(f"/m/{ID_A}/api/monitor/costs").json()
        assert first["costs_by_provider"]["commandcode"] == pytest.approx(0.004)
        assert first["total_session_cost"] == pytest.approx(0.004)
        assert panel_a.dashboard_state.get_cached("costs")["total_session_cost"] == pytest.approx(0.004)
        assert panel_b.dashboard_state.get_cached("costs") is None
        second = client.get(f"/m/{ID_B}/api/monitor/costs").json()
        assert second["costs_by_provider"]["commandcode"] == pytest.approx(0.004)
        assert second["total_session_cost"] == pytest.approx(0.004)
        panel_a.dashboard_state.set_cached("costs", {"total_session_cost": 999.0})
        assert panel_b.dashboard_state.get_cached("costs")["total_session_cost"] == pytest.approx(0.004)


def test_settings_callbacks_are_read_at_call_time(tmp_path, monkeypatch):
    server, _, _ = _two_markets(tmp_path)
    monkeypatch.setattr(
        "src.dashboard.routers.settings.SettingsEditor.read_config",
        lambda self: {"sections": [], "etag": "x"},
    )
    writes = []

    def fake_update(self, etag, updates, markets, guard=None):
        reason = guard("candidate") if guard is not None else None
        if reason is not None:
            raise SettingsError(reason, status=409)
        writes.append((etag, markets))
        return {"saved": True}

    monkeypatch.setattr("src.dashboard.routers.settings.SettingsEditor.update_config", fake_update)
    headers = {"host": "127.0.0.1:8000"}
    body = {
        "etag": "a" * 64,
        "updates": [],
        "markets": [{"pair": "BTC/USDC", "timeframe": "4h", "exchange": "binance", "provider": "googleai"}],
    }
    seen = []
    with TestClient(server.app, client=("127.0.0.1", 50000)) as client:
        initial = client.get("/api/settings/config", headers=headers)
        assert initial.status_code == 200
        assert initial.json()["active_markets"] == []
        first = [{"market_id": ID_A, "pair": "BTC/USDC", "timeframe": "4h",
                  "exchange": "binance", "provider": "googleai", "running": True}]
        server.active_markets_provider = lambda: first
        assert client.get("/api/settings/config", headers=headers).json()["active_markets"] == first
        second = [{"market_id": ID_B, "pair": "ETH/USDC", "timeframe": "1h",
                   "exchange": "kucoin", "provider": "deepseek", "running": False}]
        server.active_markets_provider = lambda: second
        assert client.get("/api/settings/config", headers=headers).json()["active_markets"] == second
        server.active_markets_provider = None
        assert client.get("/api/settings/config", headers=headers).json()["active_markets"] == []
        server.market_guard = lambda specs: seen.append(specs) or "open position on removed market"
        blocked = client.post("/api/settings/config", json=body, headers=headers)
        assert blocked.status_code == 409
        assert blocked.json()["error"] == "open position on removed market"
        assert seen == ["candidate"]
        assert writes == []
        server.market_guard = lambda specs: seen.append(specs) or None
        accepted = client.post("/api/settings/config", json=body, headers=headers)
        assert accepted.status_code == 200
        assert accepted.json() == {"saved": True}
        assert len(seen) == 2
        assert len(writes) == 1
        server.market_guard = None
        assert client.post("/api/settings/config", json=body, headers=headers).status_code == 200


def test_price_chart_uses_each_markets_exchange_and_default_timeframe(tmp_path):
    calls: list[tuple[str, str, str]] = []

    class _Exchange:
        def __init__(self, rows):
            self.rows = rows

        async def fetch_ohlcv(self, symbol, timeframe, limit=None):
            calls.append((symbol, timeframe, str(limit)))
            return self.rows

    class _ExchangeManager:
        async def find_symbol_on(self, exchange_id, symbol):
            calls.append((exchange_id, symbol, "lookup"))
            return _Exchange([[1764547200000, 1.0, 2.0, 0.5, 1.5, 10.0]])

    position_a = make_position(symbol="BTC/USDC", direction="LONG", entry_price=50000.0, size=0.01)
    position_b = make_position(symbol="ETH/USDC", direction="SHORT", entry_price=3000.0, size=1.5)
    config_a = _config(
        tmp_path / "a", CRYPTO_PAIR="BTC/USDC", TIMEFRAME="4h", PROVIDER="googleai", EXCHANGE="binance"
    )
    config_b = _config(
        tmp_path / "b", CRYPTO_PAIR="ETH/USDC", TIMEFRAME="1h", PROVIDER="deepseek", EXCHANGE="kucoin"
    )
    server = _server(
        tmp_path,
        [_panel(ID_A, config_a, position=position_a), _panel(ID_B, config_b, position=position_b)],
        exchange_manager=_ExchangeManager(),
    )
    with TestClient(server.app) as client:
        first = client.get(f"/m/{ID_A}/api/performance/price")
        second = client.get(f"/m/{ID_B}/api/performance/price")
    assert first.status_code == 200 and second.status_code == 200
    assert first.json()["pair"] == "BTC/USDC" and first.json()["timeframe"] == "4h"
    assert second.json()["pair"] == "ETH/USDC" and second.json()["timeframe"] == "1h"
    assert ("binance", "BTC/USDC", "lookup") in calls
    assert ("kucoin", "ETH/USDC", "lookup") in calls
    assert ("BTC/USDC", "4h", "540") in calls
    assert ("ETH/USDC", "1h", "720") in calls
    assert not any(call[0] == "kucoin" and call[1] == "BTC/USDC" for call in calls)


def test_dashboard_shell_has_market_bar_and_market_scoped_api_base():
    context = (STATIC_DIR / "modules" / "market_context.js").read_text(encoding="utf-8")
    bar = (STATIC_DIR / "modules" / "market_bar.js").read_text(encoding="utf-8")
    main_js = (STATIC_DIR / "main.js").read_text(encoding="utf-8")
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    assert "export function getApiBase" in context
    assert "export function setMarketId" in context
    assert "[0-9a-f]{64}" in context
    assert "/api/markets" in bar
    assert "aria-current" in bar
    assert "history.pushState" in bar
    assert "history.replaceState" in bar
    assert "params.delete('market')" in bar
    assert "dashboard:market-changed" in bar
    assert "const MARKET_TAB_IDS = new Set(['tab-overview', 'tab-brain', 'tab-model', 'tab-console'])" in bar
    assert "document.addEventListener('tab-activated', syncVisibility)" in bar
    assert "const marketTab = MARKET_TAB_IDS.has(activeTabId())" in bar
    assert "bar.hidden = !(multiMarket || listFailed) || !marketTab" in bar
    assert "header.insertAdjacentElement('afterend', bar)" in bar
    assert "setMarketId(id)" in bar
    assert "popstate" in bar
    assert "window.location.href" not in bar
    assert "proceed = await initMarketBar()" in main_js
    assert main_js.index("proceed = await initMarketBar()") < main_js.index("_safeInit('initWebSocket'")
    price = (STATIC_DIR / "modules" / "price_chart.js").read_text(encoding="utf-8")
    assert "document.documentElement.dataset.marketId" in price
    assert "localStorage.getItem(LEVELS_KEY)" not in price
    assert "initMarketBar" in main_js
    assert 'id="market-bar"' in html
    assert html.index('id="market-bar"') > html.index('id="tab-overview"')
    assert html.index('id="market-bar"') < html.index('id="stats-summary"')
    assert 'id="nav-stats"' in html
    assert 'id="tab-stats"' in html
    assert 'id="statistics-content"' in html
    assert 'id="stats-dashboard"' in html
    assert 'id="stats-equity-chart"' in html
    assert 'id="stats-drawdown-chart"' in html
    assert 'id="stats-pairs-body"' in html
    assert 'id="stats-trades-body"' in html
    assert 'id="stats-retry"' in html
    assert 'data-stats-range="all"' in html
    assert "nav-summary" not in html
    assert "tab-summary" not in html
    assert "summary-content" not in html
    assert "sidebar-markets" not in html
    assert "initSummaryPanel" not in main_js
    assert "summary_panel" not in main_js
    assert not (STATIC_DIR / "modules" / "summary_panel.js").exists()
    assert 'main.js?v=9.63' in html
    assert 'style.css?v=9.4' in html
    assert 'style.css?v=9.4' in (STATIC_DIR / "admin" / "index.html").read_text(encoding="utf-8")
    assert "markets.css?v=1.4" in html
    assert "sidebar-market-btn" not in bar
    markets_css = (STATIC_DIR / "css" / "markets.css").read_text(encoding="utf-8")
    assert "summary-table" not in markets_css
    stats_js = (STATIC_DIR / "modules" / "statistics_panel.js").read_text(encoding="utf-8")
    assert "/api/performance/account" in stats_js
    assert "tab-activated" in stats_js
    assert "dashboard:market-changed" in stats_js
    assert "dashboard:stats" in stats_js
    assert "dashboard:position" in stats_js
    assert "dashboard:costs" in stats_js
    assert "data-label=" in stats_js
    assert "BaselineSeries" in stats_js
    assert "destroyCharts" in stats_js
    assert "setInterval" not in stats_js
    assert "value === null || value === undefined" in stats_js
    performance_js = (STATIC_DIR / "modules" / "performance_chart.js").read_text(encoding="utf-8")
    assert "function finite(value)" in performance_js
    assert "const profitFactor = finite(stats.profit_factor)" in performance_js
    panels_css = (STATIC_DIR / "css" / "panels.css").read_text(encoding="utf-8")
    responsive_css = (STATIC_DIR / "css" / "responsive.css").read_text(encoding="utf-8")
    assert ".stats-data-table" in panels_css
    assert ".stats-chart" in panels_css
    assert ".stats-data-table" in responsive_css
    assert "main.js?v=9.63" in html
    for name in (
        "websocket.js", "lessons_panel.js", "log_viewer.js", "news_panel.js",
        "performance_chart.js", "price_chart.js", "vector_panel.js",
    ):
        source = (STATIC_DIR / "modules" / name).read_text(encoding="utf-8")
        assert "getApiBase" in source, name
        if name == "websocket.js":
            assert "import { getApiBase } from './market_context.js?v=" in source, name
        else:
            assert "getMarketId" in source, name
            assert "import { getApiBase, getMarketId } from './market_context.js?v=" in source, name
        assert "fetch('/api/" not in source, name
        assert "fetch(`/api/" not in source, name
        assert "new WebSocket(`/" not in source, name
    websocket = (STATIC_DIR / "modules" / "websocket.js").read_text(encoding="utf-8")
    assert "dashboard:market-changed" in websocket
    assert "${location.host}${getApiBase()}/ws" in websocket
    assert "${getApiBase()}/api/brain/post-mortems" in (STATIC_DIR / "modules" / "lessons_panel.js").read_text(encoding="utf-8")
    assert "${getApiBase()}/api/performance/price" in (STATIC_DIR / "modules" / "price_chart.js").read_text(encoding="utf-8")
    assert "${getApiBase()}/api/brain/vectors" in (STATIC_DIR / "modules" / "vector_panel.js").read_text(encoding="utf-8")
    for name in ("price_chart.js", "performance_chart.js", "vector_panel.js", "log_viewer.js"):
        source = (STATIC_DIR / "modules" / name).read_text(encoding="utf-8")
        assert "requestedMarket !== getMarketId()" in source, name
    console = (STATIC_DIR / "modules" / "console_panel.js").read_text(encoding="utf-8")
    assert "/api/console/live" in console
    assert "getMarketId" in console
    assert "dashboard:market-changed" in console
    assert "?market=${encodeURIComponent(market)}" in console
    assert "console-market" in console
    assert "API_BASE" not in console
    base_css = (STATIC_DIR / "css" / "base.css").read_text(encoding="utf-8")
    panels_css = (STATIC_DIR / "css" / "panels.css").read_text(encoding="utf-8")
    for token in ("--log-debug", "--log-info", "--log-warning", "--log-error", "--log-critical"):
        assert token in base_css
    assert ".console-market.market-tone-0" in panels_css
    assert ".console-line.lvl-info .console-level" in panels_css
    assert ".model-section-body h1" in panels_css
async def test_account_report_endpoint_serves_shared_statistics_and_equity(tmp_path):
    persistence = PersistenceManager(MagicMock(), data_dir=str(tmp_path / "data" / "trading"))
    persistence.save_trade_decision(TradeDecision(
        timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc), symbol="BTC/USDC", action="BUY",
        confidence="HIGH", price=100.0, quantity=2.0, quote_amount=200.0,
        execution_quality={"eligible": True, "paper": False},
    ))
    persistence.save_trade_decision(TradeDecision(
        timestamp=datetime(2026, 1, 1, 2, tzinfo=timezone.utc), symbol="BTC/USDC", action="CLOSE",
        confidence="HIGH", price=105.0, quantity=2.0, fee=0.0, reasoning="close",
        execution_quality={"eligible": True, "paper": False},
    ))
    account = TradingAccountService(
        MagicMock(), exchange="binance", market_type="spot", sandbox=False, initial_capital=10000.0,
    )
    account.register(
        market_id=ID_A, pair="BTC/USDC", timeframe="4h", provider="googleai", persistence=persistence,
    )
    config = _config(tmp_path / "a", CRYPTO_PAIR="BTC/USDC", TIMEFRAME="4h", PROVIDER="googleai", EXCHANGE="binance")
    panel = _panel(ID_A, config, account=account)
    server = _server(tmp_path, [panel])
    with TestClient(server.app) as client:
        response = client.get("/api/performance/account")
        stats_response = client.get("/api/performance/stats")
        history_response = client.get("/api/performance/history")
    assert response.status_code == 200 and stats_response.status_code == 200 and history_response.status_code == 200
    report = response.json()
    assert report["account"]["current_capital"] == pytest.approx(10010.0)
    assert report["account"]["realized_pnl_quote"] == pytest.approx(10.0)
    assert report["stats"]["total_trades"] == 1
    assert report["pairs"][0]["pair"] == "BTC/USDC"
    assert report["pairs"][0]["provider"] == "googleai"
    assert [point["value"] for point in report["equity"]] == [10000.0, 10010.0]
    assert report["trades"][0]["pnl_quote"] == pytest.approx(10.0)
    assert stats_response.json()["total_trades"] == 1
    assert [point["value"] for point in history_response.json()["history"]] == [10000.0, 10010.0]
    assert str(tmp_path) not in response.text
