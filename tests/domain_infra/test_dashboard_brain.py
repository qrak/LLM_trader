

import asyncio
from contextlib import ExitStack
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from src.dashboard.client_ip import resolve_client_ip
from src.dashboard.dashboard_state import DashboardState
from src.dashboard.decision_presenter import (
    build_current_market_context,
    distance_pct_or_fallback,
    extract_market_status,
)
from src.dashboard.console_buffer import ConsoleBuffer
from src.dashboard.log_stream import LogStreamHandler
from src.dashboard.market_panel import MarketPanel
from src.dashboard.routers.brain import BrainRouter
from src.dashboard.routers.console import ConsoleRouter
from src.dashboard.routers.monitor import MonitorRouter
from src.dashboard.routers.performance import PerformanceRouter
from src.dashboard.routers.ws_router import ConnectionManager
from src.dashboard.server import (
    DashboardServer,
)
from src.trading.brain import TradingBrainService

REPO_ROOT = Path(__file__).resolve().parents[2]
from src.trading.data_models import VectorSearchResult
from tests.conftest import make_config, make_position

STATIC_DIR = Path(__file__).resolve().parents[2] / "src" / "dashboard" / "static"

HARD_EXIT_CONFIG = {
    "TIMEFRAME": "4h",
    "STOP_LOSS_TYPE": "hard",
    "STOP_LOSS_CHECK_INTERVAL": "15m",
    "TAKE_PROFIT_TYPE": "hard",
    "TAKE_PROFIT_CHECK_INTERVAL": "15m",
}

EXIT_MANAGEMENT_HARD_15M = {
    "stop_loss_type": "hard",
    "stop_loss_check_interval": "15m",
    "take_profit_type": "hard",
    "take_profit_check_interval": "15m",
}

RISK_MANAGEMENT_HARD_15M = {
    "current": EXIT_MANAGEMENT_HARD_15M,
    "at_entry": EXIT_MANAGEMENT_HARD_15M,
    "current_labels": {"stop_loss": "hard / 15m", "take_profit": "hard / 15m"},
    "at_entry_labels": {"stop_loss": "hard / 15m", "take_profit": "hard / 15m"},
    "policy_changed": False,
}

LIFECYCLE_IDLE = {
    "status": "idle",
    "started_at": None,
    "completed_at": None,
    "message": "",
    "sequence": 0,
}

DEFAULT_STATISTICS = {
    "total_trades": 0,
    "winning_trades": 0,
    "losing_trades": 0,
    "win_rate": 0.0,
    "total_pnl_pct": 0.0,
    "total_pnl_quote": 0.0,
    "initial_capital": 10000.0,
    "current_capital": 10000.0,
    "avg_trade_pct": 0.0,
    "best_trade_pct": 0.0,
    "worst_trade_pct": 0.0,
    "max_drawdown_pct": 0.0,
    "avg_drawdown_pct": 0.0,
    "sharpe_ratio": 0.0,
    "sortino_ratio": 0.0,
    "profit_factor": 0.0,
}

NO_STORE_BROWSER = "no-store, no-cache, must-revalidate, proxy-revalidate"
API_BROWSER = "public, max-age=15"
API_EDGE = "public, max-age=60, stale-while-revalidate=30, stale-if-error=300"
ASSET_BROWSER = "public, max-age=3600"
ASSET_EDGE = "public, max-age=86400, stale-while-revalidate=3600, stale-if-error=86400"
SHELL_BROWSER = "public, max-age=30, must-revalidate"
SHELL_EDGE = "public, max-age=300, stale-while-revalidate=60, stale-if-error=600"
IMMUTABLE_BROWSER = "public, max-age=31536000, immutable"
IMMUTABLE_EDGE = (
    "public, max-age=31536000, stale-while-revalidate=86400, stale-if-error=604800"
)

POST_MORTEM_RECENT = {
    "id": 1,
    "symbol": "BTC/USDC",
    "verdict": "good_exit",
    "lesson_learned": "Follow the plan",
    "pnl_pct": 2.5,
}

POST_MORTEM_SEARCHED = {
    "id": 2,
    "symbol": "BTC/USDC",
    "verdict": "held_too_long",
    "lesson_learned": "Take profit earlier",
    "llm_analysis": "Breakout failed",
}


def hard_exit_config(data_dir) -> object:

    return make_config(DATA_DIR=str(data_dir), **HARD_EXIT_CONFIG)


def market_config(**overrides) -> SimpleNamespace:
    config = make_config(**overrides)
    config.MARKET = SimpleNamespace(exchange=overrides.get("EXCHANGE", "binance"))
    return config


def market_panel(config, *, market_id="a" * 64, brain_service=None, vector_memory=None,
                 analysis_engine=None, persistence=None, post_mortem_repo=None):
    return MarketPanel(
        market_id=market_id,
        config=config,
        brain_service=brain_service,
        vector_memory=vector_memory,
        analysis_engine=analysis_engine,
        persistence=persistence,
        post_mortem_repo=post_mortem_repo,
        dashboard_state=DashboardState(),
    )


def persist_previous_response(root: Path, raw: str) -> Path:

    path = root / "trading" / "previous_response.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(raw, encoding="utf-8")
    return path


def flat_persistence() -> MagicMock:

    persistence = MagicMock()
    persistence.load_position.return_value = None
    return persistence


def brain_router(
    config,
    *,
    state=None,
    vector_memory=None,
    persistence=None,
    exchange_manager=None,
    post_mortem_repo=None,
) -> BrainRouter:

    return BrainRouter(
        config=config,
        logger=MagicMock(),
        dashboard_state=DashboardState() if state is None else state,
        vector_memory=vector_memory,
        unified_parser=None,
        persistence=persistence,
        exchange_manager=exchange_manager,
        post_mortem_repo=post_mortem_repo,
    )


def performance_router(config, state, persistence=None, exchange_manager=None) -> PerformanceRouter:

    if not hasattr(config, "MARKET"):
        config.MARKET = SimpleNamespace(exchange="binance")
    return PerformanceRouter(
        config=config,
        logger=MagicMock(),
        dashboard_state=state,
        persistence=persistence,
        exchange_manager=exchange_manager,
    )


def vector_memory_double(experiences, *, trade_count, min_trades=3) -> MagicMock:

    memory = MagicMock()
    memory.trade_count = trade_count
    memory.MIN_EVIDENCE_TRADES = min_trades
    memory.semantic_rule_count = 0
    memory.compute_confidence_stats.return_value = {}
    memory.compute_adx_performance.return_value = {}
    memory.compute_factor_performance.return_value = {}
    memory.retrieve_similar_experiences.return_value = experiences
    memory.get_all_experiences.return_value = experiences
    memory.condition_match_score.return_value = None
    memory.condition_match_detail.return_value = (None, 0, 0)
    memory.RETRIEVAL_OVERFETCH_MULTIPLIER = 5
    return memory


def confidence_experiences() -> list:

    return [
        VectorSearchResult("a", "doc", 1.0, 0.0, 1.0, {"confidence": "HIGH"}),
        VectorSearchResult("b", "doc", 2.0, 0.0, 2.0, {"confidence": "weird"}),
        VectorSearchResult("c", "doc", 3.0, 0.0, 3.0, {}),
    ]


def exchange_double(ticker=None, error=None) -> MagicMock:

    exchange = MagicMock()
    exchange.fetch_ticker = (
        AsyncMock(side_effect=error) if error else AsyncMock(return_value=ticker)
    )
    return exchange


def exchange_manager_for(exchange) -> MagicMock:

    manager = MagicMock()
    manager.find_symbol_exchange = AsyncMock(return_value=(exchange, "binance"))
    return manager


def without_last_updated(payload: dict) -> dict:

    return {key: value for key, value in payload.items() if key != "last_updated"}


def assert_cache_policy(response, expected_status, browser_policy, edge_policy) -> None:

    assert response.status_code == expected_status
    assert response.headers["Cache-Control"] == browser_policy
    assert response.headers["CDN-Cache-Control"] == edge_policy
    assert response.headers["Cloudflare-CDN-Cache-Control"] == edge_policy


@pytest.fixture
def dashboard_server(tmp_path) -> DashboardServer:

    config = market_config(DATA_DIR=str(tmp_path), DEMO_QUOTE_CAPITAL=10000.0)
    panel = market_panel(
        config,
        brain_service=MagicMock(),
        vector_memory=MagicMock(),
        analysis_engine=MagicMock(),
        persistence=flat_persistence(),
    )
    return DashboardServer(
        markets=[panel],
        config=config,
        logger=MagicMock(),
        unified_parser=MagicMock(),
        exchange_manager=MagicMock(),
        cost_storage=_FakeCostStorage(),
    )


@pytest.fixture
def client(dashboard_server) -> TestClient:

    with TestClient(dashboard_server.app) as test_client:
        yield test_client


class _FakeCostStorage:
    PROVIDERS = ("openrouter", "google", "deepseek", "opencode", "commandcode", "meta", "custom")

    def __init__(self) -> None:
        self._costs = {"commandcode": 0.004}

    def get_provider_costs(self, provider: str) -> SimpleNamespace:
        return SimpleNamespace(total_cost=self._costs.get(provider, 0.0))


def test_costs_include_commandcode(client):
    payload = client.get("/api/monitor/costs").json()

    assert payload["costs_by_provider"]["commandcode"] == pytest.approx(0.004)
    assert payload["total_session_cost"] == pytest.approx(0.004)
    assert payload["formatted_total"] == "$0.004000"
    assert set(payload["costs_by_provider"]) == set(_FakeCostStorage.PROVIDERS)


def test_costs_read_the_injected_storage_without_building_one(client, monkeypatch):
    monkeypatch.setattr(
        "src.dashboard.routers.monitor.CostStorage.__init__",
        lambda self, *args, **kwargs: pytest.fail("a request must not construct CostStorage"),
    )

    assert client.get("/api/monitor/costs").status_code == 200


async def test_last_prompt_carries_the_system_prompt_unchanged(tmp_path):
    engine = MagicMock()
    engine.last_generated_prompt = (
        "## Trading Context\n- Symbol: BTC/USDC\n\n## Raw OHLCV\n\n### 4h OHLCV\ntime,open,high,low,close,volume\n"
        "2026-12-06 00:00,1,2,0,1.5,10\n\n## Technical (4h)\n- ADX 51.3"
    )
    engine.last_generated_system_prompt = "## Trading Brain\n- learned rule"
    engine.last_prompt_timestamp = "2026-12-07T01:00:00+00:00"
    engine.last_prompt_metadata = {"prompt_version": "trading-analysis-prompt-v2.30"}
    engine.last_prompt_lint = {"warnings": []}
    router = MonitorRouter(
        make_config(DATA_DIR=str(tmp_path)), MagicMock(), MagicMock(), engine, MagicMock(), None,
    )

    payload = await router.get_last_prompt()

    assert payload["source"] == "memory"
    assert payload["system_prompt"] == "## Trading Brain\n- learned rule"
    assert "<truncated>" in payload["prompt"]
    assert "time,open,high,low,close,volume" not in payload["prompt"]
    assert "## Technical (4h)" in payload["prompt"]


async def test_last_prompt_reads_both_halves_from_disk(tmp_path):
    trading = tmp_path / "trading"
    trading.mkdir()
    (trading / "previous_response.json").write_text(
        json.dumps({"response": {"text_analysis": "older"}, "timestamp": "2026-12-06T21:00:00+00:00",
                    "prompt": "## Trading Context\n- Symbol: BTC/USDC"}),
        encoding="utf-8",
    )
    (trading / "system_prompt.json").write_text(
        json.dumps({"system_prompt": "## Analytical Framework\n- rules", "timestamp": "2026-12-06T21:00:00+00:00"}),
        encoding="utf-8",
    )
    engine = MagicMock()
    engine.last_generated_prompt = None
    router = MonitorRouter(
        make_config(DATA_DIR=str(tmp_path)), MagicMock(), MagicMock(), engine, MagicMock(), None,
    )

    payload = await router.get_last_prompt()

    assert payload["source"] == "disk"
    assert payload["prompt"] == "## Trading Context\n- Symbol: BTC/USDC"
    assert payload["system_prompt"] == "## Analytical Framework\n- rules"


async def test_last_prompt_survives_a_missing_system_prompt_file(tmp_path):
    trading = tmp_path / "trading"
    trading.mkdir()
    (trading / "previous_response.json").write_text(
        json.dumps({"response": {"text_analysis": "older"}, "prompt": "## Trading Context\n- Symbol: BTC/USDC"}),
        encoding="utf-8",
    )
    engine = MagicMock()
    engine.last_generated_prompt = None
    router = MonitorRouter(
        make_config(DATA_DIR=str(tmp_path)), MagicMock(), MagicMock(), engine, MagicMock(), None,
    )

    payload = await router.get_last_prompt()

    assert payload["source"] == "disk"
    assert payload["system_prompt"] is None


async def test_an_empty_news_read_is_not_cached(dashboard_server):
    rag = MagicMock()
    rag.get_news_cache_snapshot.return_value = []
    panel = dashboard_server.markets[0]
    router = MonitorRouter(
        panel.config, MagicMock(), panel.dashboard_state, MagicMock(), rag, None,
    )

    assert (await router.get_news())["count"] == 0
    rag.get_news_cache_snapshot.return_value = [{"title": "Late", "url": "https://example.org/x"}]
    assert (await router.get_news())["count"] == 1


@pytest.mark.parametrize("source", ["disk", "cache", "rag"])
def test_news_preview_preserves_cards_without_full_bodies(client, dashboard_server, tmp_path, source):
    articles = [
        {
            "title": f"News {index}", "url": "https://example.org/news",
            "body": "Full article " * 1000, "body_lower": "full article " * 1000,
            "published_on": 1700000000, "source_info": {"name": "Publisher"},
            "detected_coins": ["BTC"], "categories": "Bitcoin|Markets", "tags": "BTC",
        }
        for index in range(43)
    ]
    original = json.loads(json.dumps(articles))
    panel = dashboard_server.markets[0]
    if source == "cache":
        panel.dashboard_state.set_cached("news", articles)
    elif source == "rag":
        panel.analysis_engine.rag_engine.get_news_cache_snapshot.return_value = articles
    else:
        panel.analysis_engine.rag_engine.get_news_cache_snapshot.return_value = []
        (tmp_path / "crypto_news.json").write_text(json.dumps({"articles": articles}), encoding="utf-8")
    response = client.get("/api/monitor/news?preview=true")
    assert response.status_code == 200
    preview = response.json()
    assert preview["count"] == 43
    assert len(preview["articles"]) == 30
    for full, short in zip(articles, preview["articles"], strict=False):
        assert short["body"] == full["body"][:301]
        assert "body_lower" not in short
        for key in ("title", "url", "published_on", "source_info", "detected_coins", "categories", "tags"):
            assert short[key] == full[key]
    assert client.get("/api/monitor/news").json() == {"articles": original, "count": 43}
    assert articles == original
    assert len(response.content) < len(json.dumps(original).encode()) / 10


@pytest.mark.parametrize("article,expected", [
    ({"summary": "Summary only"}, "Summary only"),
    ({"body": "", "summary": "Fallback summary"}, "Fallback summary"),
    ({}, ""),
])
def test_news_preview_keeps_summary_fallback(client, dashboard_server, article, expected):
    dashboard_server.markets[0].dashboard_state.set_cached("news", [article])
    assert client.get("/api/monitor/news?preview=true").json() == {
        "articles": [{"body": expected}], "count": 1,
    }


def test_news_preview_empty_state(client, dashboard_server):
    dashboard_server.markets[0].dashboard_state.set_cached("news", [])
    assert client.get("/api/monitor/news?preview=true").json() == {"articles": [], "count": 0}


@pytest.mark.parametrize("with_brain", [True, False])
def test_dashboard_startup_connects_analysis_news_to_http(tmp_path, with_brain):
    articles = [{"title": "Memory-only news", "body": "Full body", "url": "https://example.org"}]
    analysis = MagicMock()
    analysis.rag_engine.get_news_cache_snapshot.return_value = articles
    memory = MagicMock()
    memory.trade_count = 0
    brain_service = (
        TradingBrainService(MagicMock(), flat_persistence(), memory, timeframe_minutes=240)
        if with_brain else None
    )
    config = market_config(DATA_DIR=str(tmp_path))
    panel = market_panel(
        config,
        brain_service=brain_service,
        vector_memory=memory,
        analysis_engine=analysis,
        persistence=flat_persistence(),
    )
    server = DashboardServer(
        markets=[panel],
        config=config,
        logger=MagicMock(),
        unified_parser=MagicMock(),
        exchange_manager=MagicMock(),
    )
    with TestClient(server.app) as http:
        assert http.get("/api/monitor/news").json() == {"articles": articles, "count": 1}
        assert http.get("/api/monitor/news?preview=true").json() == {"articles": articles, "count": 1}
    analysis.rag_engine.get_news_cache_snapshot.assert_called_once_with()


@pytest.mark.parametrize("with_analysis", [True, False])
def test_dashboard_news_retains_disk_fallback_without_rag(tmp_path, with_analysis):
    articles = [{"title": "Persisted news", "body": "Full body"}]
    (tmp_path / "crypto_news.json").write_text(json.dumps({"articles": articles}), encoding="utf-8")
    analysis = MagicMock() if with_analysis else None
    if analysis is not None:
        analysis.rag_engine = None
    config = market_config(DATA_DIR=str(tmp_path))
    panel = market_panel(
        config,
        analysis_engine=analysis,
        persistence=flat_persistence(),
    )
    server = DashboardServer(
        markets=[panel],
        config=config,
        logger=MagicMock(),
        unified_parser=MagicMock(),
        exchange_manager=MagicMock(),
    )
    with TestClient(server.app) as http:
        assert http.get("/api/monitor/news").json() == {"articles": articles, "count": 1}


def test_build_current_market_context_renders_indicators_and_exit_execution(tmp_path, monkeypatch):
    class _Sroda(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 9, 16, 12, 0, tzinfo=tz or timezone.utc)

    monkeypatch.setattr("src.dashboard.decision_presenter.datetime", _Sroda)
    persist_previous_response(
        tmp_path,
        json.dumps(
            {
                "response": {
                    "text_analysis": "SIGNAL: UPDATE\nConfidence: 82%\nTrend remains bearish.",
                    "adx": 18.1,
                    "rsi": 40.5,
                    "atr_percent": 1.2,
                    "plus_di": 14.8,
                    "minus_di": 24.2,
                    "macd_line": -268.6,
                    "macd_signal": -28.0,
                    "net_flow_ratio": -0.7,
                    "bb_upper": 72140.5,
                    "bb_lower": 68571.7,
                    "current_price": 68795.96,
                },
                "timestamp": "2026-03-27T00:00:50.843610+00:00",
            }
        ),
    )

    display_context, query_document = build_current_market_context(
        hard_exit_config(tmp_path), MagicMock()
    )

    assert display_context == (
        "BEARISH + Low ADX + LOW Volatility + MACD BEARISH + Volume DISTRIBUTION"
        " + Price at BB LOWER + Exit Execution: SL hard/15m | TP hard/15m"
    )
    assert query_document.startswith(
        f"{display_context} Indicators: ADX=18.1 (Low ADX) | RSI=40.5 (NEUTRAL)"
        " | Vol=LOW | MACD=BEARISH | BB=LOWER | VolState=DISTRIBUTION"
    )

    persist_previous_response(
        tmp_path,
        json.dumps(
            {
                "technical_data": {
                    "adx": 28.0,
                    "rsi": 61.0,
                    "atr_percent": 2.1,
                    "plus_di": 30.0,
                    "minus_di": 10.0,
                },
                "response": {"current_price": 70000.0},
            }
        ),
    )
    soft_tp_config = make_config(
        DATA_DIR=str(tmp_path),
        **{
            **HARD_EXIT_CONFIG,
            "TAKE_PROFIT_TYPE": "soft",
            "TAKE_PROFIT_CHECK_INTERVAL": "4h",
        },
    )

    display_context, query_document = build_current_market_context(soft_tp_config, MagicMock())

    assert display_context == (
        "BULLISH + High ADX + MEDIUM Volatility + RSI STRONG"
        " + Exit Execution: SL hard/15m | TP soft/4h"
    )
    assert "Indicators: ADX=28.0 (High ADX)" in query_document
    assert "Exit Execution: SL hard/15m | TP soft/4h" in query_document


def test_build_current_market_context_returns_empty_pair_for_unusable_payloads(tmp_path):
    persist_previous_response(tmp_path, json.dumps([]))

    assert build_current_market_context(hard_exit_config(tmp_path), MagicMock()) == ("", "")

    persist_previous_response(tmp_path, '{"response": ')
    logger = MagicMock()

    assert build_current_market_context(hard_exit_config(tmp_path), logger) == ("", "")
    logger.error.assert_called_once_with("Failed to build market context", exc_info=True)


def test_build_current_market_context_falls_back_to_text_status(tmp_path):
    persist_previous_response(
        tmp_path,
        json.dumps(
            {
                "response": {
                    "text_analysis": "The structure remains bearish.\nSIGNAL: UPDATE\n"
                    "Confidence: 82%"
                }
            }
        ),
    )

    display_context, query_document = build_current_market_context(
        hard_exit_config(tmp_path), MagicMock()
    )

    assert display_context == (
        "BEARISH + Low ADX + MEDIUM Volatility"
        " + Exit Execution: SL hard/15m | TP hard/15m"
    )
    assert query_document == display_context


@pytest.mark.parametrize(
    ("parser_block", "payload", "expected"),
    [
        (
            None,
            {
                "response": {
                    "text_analysis": "SIGNAL: UPDATE\nConfidence: 82%\n"
                    "The structure remains bearish.\n```json\n{bad json}\n```",
                    "adx": 18.1,
                    "rsi": 40.5,
                    "plus_di": 14.8,
                    "minus_di": 24.2,
                }
            },
            {"trend": "BEARISH", "action": "UPDATE", "confidence": 82, "adx": 18.1, "rsi": 40.5},
        ),
        (
            {"signal": "UPDATE", "confidence": 75},
            {
                "response": {
                    "text_analysis": '```json\n{"analysis": {"signal": "UPDATE", '
                    '"confidence": 75}}\n```',
                    "adx": 19.9,
                    "rsi": 61.0,
                    "plus_di": 30.0,
                    "minus_di": 16.8,
                }
            },
            {"trend": "BULLISH", "action": "UPDATE", "confidence": 75, "adx": 19.9, "rsi": 61.0},
        ),
        (
            None,
            {"response": {"text_analysis": "Momentum stays BULLISH"}},
            {"trend": "BULLISH", "action": "--", "confidence": "--", "adx": None, "rsi": None},
        ),
        (
            None,
            {"response": {"text_analysis": "SIGNAL: BUY\nConfidence: 82.5%"}},
            {"trend": "NEUTRAL", "action": "BUY", "confidence": 82.5, "adx": None, "rsi": None},
        ),
    ],
    ids=["text_fallback", "parsed_json_block", "text_without_signal", "fractional_confidence"],
)
def test_extract_market_status_merges_text_and_technical_data(parser_block, payload, expected):
    parser = MagicMock()
    parser.extract_json_block.return_value = parser_block

    status = extract_market_status(payload, parser)

    assert status == expected
    parser.extract_json_block.assert_called_once_with(
        payload["response"]["text_analysis"], unwrap_key="analysis"
    )


async def test_get_active_rules_maps_metadata_and_rewrites_unknown_exit_profile(tmp_path):
    vector_memory = MagicMock()
    vector_memory.get_active_rules.return_value = [
        {
            "rule_id": "rule-ai-1",
            "text": "AI MISTAKE: high confidence breakout failed in chop",
            "metadata": {
                "rule_type": "ai_mistake",
                "source_trades": 3,
                "wins": 0,
                "losses": 3,
                "win_rate": 0.0,
                "avg_pnl_pct": -0.8,
                "mistake_type": "sideways_overconfidence",
                "entry_confidence": "HIGH",
                "failed_assumption": "expected breakout continuation",
                "failure_reason": "AI used HIGH confidence in chop",
                "recommended_adjustment": "downgrade confidence until ADX confirms expansion",
                "dominant_exit_profile": "SL hard/1m | TP soft/15m",
                "dominant_stop_loss_type": "hard",
                "dominant_stop_loss_interval": "1m",
                "dominant_take_profit_type": "soft",
                "dominant_take_profit_interval": "15m",
                "freshness_label": "fresh",
                "freshness_score": 97.5,
                "evidence_score": 70.0,
                "final_score": 82.0,
                "support_count": 3,
                "validation_hit_count": 2,
                "contradiction_count": 1,
                "source_timeframe_minutes": 240,
                "source_timeframe_bucket": "swing",
            },
            "final_score": 82.0,
        }
    ]
    router = brain_router(hard_exit_config(tmp_path), vector_memory=vector_memory)

    rules = await router.get_active_rules()

    assert len(rules) == 1
    expected_mapping = {
        "rule_text": "AI MISTAKE: high confidence breakout failed in chop",
        "rule_type": "ai_mistake",
        "source_trades": 3,
        "mistake_type": "sideways_overconfidence",
        "entry_confidence": "HIGH",
        "failed_assumption": "expected breakout continuation",
        "dominant_exit_profile": "SL hard/1m | TP soft/15m",
        "dominant_stop_loss_interval": "1m",
        "dominant_take_profit_interval": "15m",
        "freshness_label": "fresh",
        "freshness_score": 97.5,
        "final_score": 82.0,
        "support_count": 3,
        "validation_hit_count": 2,
        "contradiction_count": 1,
        "source_timeframe_bucket": "swing",
    }
    assert {field: rules[0][field] for field in expected_mapping} == expected_mapping

    legacy_memory = MagicMock()
    legacy_memory.get_active_rules.return_value = [
        {
            "rule_id": "rule_best_long_bullish_high_adx_sl_unknown_unknown_tp_unknown_unknown",
            "text": "LONG trades perform well. Exit profile: SL unknown/unknown"
            " | TP unknown/unknown. (3 wins)",
            "metadata": {
                "rule_type": "best_practice",
                "source_trades": 3,
                "dominant_exit_profile": "SL unknown/unknown | TP unknown/unknown",
                "dominant_stop_loss_type": "unknown",
                "dominant_take_profit_type": "unknown",
            },
        }
    ]
    rewritten = await brain_router(
        hard_exit_config(tmp_path), vector_memory=legacy_memory
    ).get_active_rules()

    assert rewritten[0]["rule_text"] == (
        "LONG trades perform well. Exit profile: SL hard/15m | TP hard/15m. (3 wins)"
    )
    assert rewritten[0]["dominant_exit_profile"] == "SL hard/15m | TP hard/15m"


async def test_get_active_rules_returns_empty_without_memory_or_when_retrieval_fails(tmp_path):
    config = hard_exit_config(tmp_path)

    assert await brain_router(config).get_active_rules() == []

    broken_memory = MagicMock()
    broken_memory.get_active_rules.side_effect = RuntimeError("chroma unreachable")

    assert await brain_router(config, vector_memory=broken_memory).get_active_rules() == []


async def test_get_active_rules_reports_scope_and_marks_the_live_mismatch(tmp_path):
    state = DashboardState()
    state.set_cached("brain_status", {"trend": "BEARISH", "adx": 40})
    vector_memory = MagicMock()
    vector_memory.get_active_rules.return_value = [
        {
            "rule_id": "rule-1",
            "text": "SHORT trades perform well in BEARISH market",
            "metadata": {"regime": "BEARISH", "adx_bucket": "HIGH_ADX", "direction": "SHORT"},
        },
        {
            "rule_id": "rule-2",
            "text": "LONG trades in BULLISH market exit via stop_loss",
            "metadata": {"regime": "BULLISH"},
        },
        {"rule_id": "rule-3", "text": "Avoid overtrading", "metadata": {}},
    ]
    router = brain_router(hard_exit_config(tmp_path), state=state, vector_memory=vector_memory)

    rules = await router.get_active_rules()

    assert [
        (rule["direction"], rule["regime"], rule["adx_bucket"], rule["scope_matches_now"])
        for rule in rules
    ] == [
        ("SHORT", "BEARISH", "HIGH_ADX", True),
        (None, "BULLISH", None, False),
        (None, None, None, None),
    ]


async def test_get_active_rules_leaves_the_scope_unknown_without_a_live_snapshot(tmp_path):
    vector_memory = MagicMock()
    vector_memory.get_active_rules.return_value = [
        {"rule_id": "rule-1", "text": "SHORT in BEARISH", "metadata": {"regime": "BEARISH"}}
    ]
    router = brain_router(hard_exit_config(tmp_path), vector_memory=vector_memory)

    rules = await router.get_active_rules()

    assert rules[0]["scope_matches_now"] is None


async def test_get_active_rules_marks_which_rules_reach_the_prompt(tmp_path):
    state = DashboardState()
    state.set_cached("brain_status", {"trend": "BEARISH", "adx": 40})
    vector_memory = MagicMock()
    vector_memory.get_active_rules.return_value = [
        {
            "rule_id": "legacy-best-practice",
            "text": "Legacy best practice",
            "metadata": {"rule_type": "best_practice", "regime": "BEARISH", "adx_bucket": "HIGH_ADX"},
        },
        {
            "rule_id": "out-of-scope",
            "text": "Other regime anti-pattern",
            "metadata": {"rule_type": "anti_pattern", "regime": "BULLISH"},
        },
        {
            "rule_id": "supported",
            "text": "Supported best practice",
            "metadata": {
                "rule_type": "best_practice",
                "regime": "BEARISH",
                "adx_bucket": "HIGH_ADX",
                "evidence_method": "fisher_exact_one_sided",
                "evidence_p_value": 0.01,
                "evidence_alpha": 0.05,
                "expectancy_pct": 1.5,
            },
        },
    ]
    vector_memory.get_rule_prompt_recall.return_value = {
        "served_rule_ids": ["supported"],
        "rendered_rule_ids": ["supported"],
        "eligible_rule_ids": ["supported"],
        "adx": 40,
        "trend_direction": "BEARISH",
    }
    router = brain_router(hard_exit_config(tmp_path), state=state, vector_memory=vector_memory)

    rules = await router.get_active_rules()

    assert {
        rule["rule_id"]: (
            rule["prompt_included"], rule["prompt_exclusion"], rule["evidence_supported"],
            rule["prompt_eligible"],
        )
        for rule in rules
    } == {
        "legacy-best-practice": (False, "evidence", False, False),
        "out-of-scope": (False, "scope", True, False),
        "supported": (True, None, True, True),
    }


async def test_get_active_rules_separates_eligible_limit_budget_and_served(tmp_path):
    vector_memory = MagicMock()
    supported_meta = {
        "rule_type": "anti_pattern",
        "regime": "BEARISH",
        "adx_bucket": "HIGH_ADX",
    }
    vector_memory.get_active_rules.return_value = [
        {"rule_id": f"rule-{index}", "text": f"Rule {index}", "metadata": dict(supported_meta)}
        for index in range(4)
    ]
    vector_memory.get_rule_prompt_recall.return_value = {
        "served_rule_ids": ["rule-0", "rule-1", "rule-2"],
        "rendered_rule_ids": ["rule-0", "rule-1", "rule-2"],
        "eligible_rule_ids": ["rule-0", "rule-1", "rule-2", "rule-3"],
        "adx": 40,
        "trend_direction": "BEARISH",
    }
    router = brain_router(hard_exit_config(tmp_path), vector_memory=vector_memory)

    limited = await router.get_active_rules()

    assert [(rule["prompt_eligible"], rule["prompt_included"], rule["prompt_exclusion"]) for rule in limited] == [
        (True, True, None),
        (True, True, None),
        (True, True, None),
        (True, False, "limit"),
    ]

    vector_memory.get_rule_prompt_recall.return_value = {
        "served_rule_ids": [],
        "rendered_rule_ids": ["rule-0"],
        "eligible_rule_ids": ["rule-0"],
        "adx": 40,
        "trend_direction": "BEARISH",
    }
    vector_memory.get_active_rules.return_value = [
        {"rule_id": "rule-0", "text": "Rule 0", "metadata": dict(supported_meta)}
    ]
    router = brain_router(hard_exit_config(tmp_path), state=DashboardState(), vector_memory=vector_memory)

    budgeted = await router.get_active_rules()

    assert budgeted[0]["prompt_eligible"] is True
    assert budgeted[0]["prompt_exclusion"] == "budget"
    assert budgeted[0]["prompt_included"] is False


async def test_get_active_rules_ignores_missing_current_adx_like_the_prompt_builder(tmp_path):
    vector_memory = MagicMock()
    vector_memory.get_active_rules.return_value = [
        {
            "rule_id": "rule-high-adx",
            "text": "High ADX rule",
            "metadata": {
                "rule_type": "anti_pattern",
                "regime": "BEARISH",
                "adx_bucket": "HIGH_ADX",
            },
        }
    ]
    vector_memory.get_rule_prompt_recall.return_value = {
        "served_rule_ids": ["rule-high-adx"],
        "rendered_rule_ids": ["rule-high-adx"],
        "eligible_rule_ids": ["rule-high-adx"],
        "adx": 0,
        "trend_direction": "BEARISH",
    }
    router = brain_router(hard_exit_config(tmp_path), vector_memory=vector_memory)

    rules = await router.get_active_rules()

    assert rules[0]["scope_matches_now"] is True
    assert rules[0]["prompt_eligible"] is True
    assert rules[0]["prompt_included"] is True
    assert rules[0]["prompt_exclusion"] is None


async def test_get_active_rules_does_not_claim_inclusion_before_any_prompt_build(tmp_path):
    vector_memory = MagicMock()
    vector_memory.get_rule_prompt_recall.return_value = None
    vector_memory.get_active_rules.return_value = [
        {
            "rule_id": "rule-unknown-recall",
            "text": "Eligible rule",
            "metadata": {"rule_type": "anti_pattern", "regime": "BEARISH"},
        }
    ]
    state = DashboardState()
    state.set_cached("brain_status", {"trend": "BEARISH", "adx": 40})
    router = brain_router(hard_exit_config(tmp_path), state=state, vector_memory=vector_memory)

    rules = await router.get_active_rules()

    assert rules[0]["prompt_eligible"] is True
    assert rules[0]["prompt_included"] is False
    assert rules[0]["prompt_exclusion"] == "not_served"


async def test_get_current_position_recomputes_missing_distance_percentages(tmp_path):
    entry_price, stop_loss, take_profit = 69009.78, 69350.00, 65612.00
    position = make_position(
        entry_price=entry_price,
        stop_loss=stop_loss,
        take_profit=take_profit,
        size=0.1,
        direction="SHORT",
        symbol="BTC/USDC",
        confidence="HIGH",
        sl_distance_pct=0.0,
        tp_distance_pct=0.0,
        rr_ratio_at_entry=2.2,
        stop_loss_type_at_entry="hard",
        stop_loss_check_interval_at_entry="15m",
        take_profit_type_at_entry="hard",
        take_profit_check_interval_at_entry="15m",
    )
    persistence = MagicMock()
    persistence.load_position.return_value = position
    router = brain_router(
        hard_exit_config(tmp_path),
        state=DashboardState(current_price=68366.03),
        persistence=persistence,
    )

    result = await router.get_current_position()

    assert result["has_position"] is True
    assert result["venue_stop_price"] is None
    venue_stop_provider = MagicMock(return_value=70000.0)
    router.dashboard_state.venue_stop_provider = venue_stop_provider
    assert (await router.get_current_position())["venue_stop_price"] == 70000.0
    assert venue_stop_provider.call_args.args[0]["stop_loss"] == stop_loss
    venue_stop_provider.return_value = None
    assert (await router.get_current_position())["venue_stop_price"] is None
    assert result["sl_distance_pct"] == pytest.approx(abs(stop_loss - entry_price) / entry_price)
    assert result["tp_distance_pct"] == pytest.approx(abs(take_profit - entry_price) / entry_price)
    assert result["exit_management"] == EXIT_MANAGEMENT_HARD_15M
    assert result["exit_management_at_entry"] == result["exit_management"]
    assert result["risk_management"] == RISK_MANAGEMENT_HARD_15M
    assert {
        "direction": result["direction"],
        "symbol": result["symbol"],
        "entry_price": result["entry_price"],
        "stop_loss": result["stop_loss"],
        "take_profit": result["take_profit"],
        "rr_ratio": result["rr_ratio"],
        "size": result["size"],
        "confidence": result["confidence"],
        "current_price": result["current_price"],
        "entry_time": result["entry_time"],
    } == {
        "direction": "SHORT",
        "symbol": "BTC/USDC",
        "entry_price": entry_price,
        "stop_loss": stop_loss,
        "take_profit": take_profit,
        "rr_ratio": 2.2,
        "size": 0.1,
        "confidence": "HIGH",
        "current_price": 68366.03,
        "entry_time": "2026-09-17T00:00:00+00:00",
    }


def test_distance_pct_or_fallback_prefers_stored_positive_percentage():
    assert distance_pct_or_fallback(2.5, 100.0, 90.0) == 2.5
    assert distance_pct_or_fallback(0.0, 100.0, 90.0) == pytest.approx(0.1)
    assert distance_pct_or_fallback(-3.0, 100.0, 90.0) == pytest.approx(0.1)
    assert distance_pct_or_fallback(None, 100.0, 110.0) == pytest.approx(0.1)
    assert distance_pct_or_fallback(None, 0.0, 90.0) == 0.0


async def test_get_current_position_reports_missing_persistence_and_flat_payloads(tmp_path):
    config = hard_exit_config(tmp_path)

    without_persistence = await brain_router(config).get_current_position()

    assert without_persistence == {"has_position": False, "error": "Persistence not available"}

    priced = brain_router(
        config, state=DashboardState(current_price=123.0), persistence=flat_persistence()
    )
    assert await priced.get_current_position() == {
        "has_position": False,
        "current_price": 123.0,
        "exit_management": EXIT_MANAGEMENT_HARD_15M,
        "risk_management": RISK_MANAGEMENT_HARD_15M,
        "lifecycle": {"available": False},
    }

    persist_previous_response(tmp_path, json.dumps({"prompt": "Current Price: $68,366.03 USD"}))
    parsed = await brain_router(config, persistence=flat_persistence()).get_current_position()

    assert parsed == {
        "has_position": False,
        "current_price": 68366.03,
        "exit_management": EXIT_MANAGEMENT_HARD_15M,
        "risk_management": RISK_MANAGEMENT_HARD_15M,
        "lifecycle": {"available": False},
    }


async def test_get_brain_status_merges_defaults_config_and_statistics(tmp_path):
    config = hard_exit_config(tmp_path)
    trading_dir = tmp_path / "trading"
    trading_dir.mkdir()
    (trading_dir / "statistics.json").write_text(
        json.dumps({"total_trades": 12, "win_rate": 58.3, "current_capital": 11234.5}),
        encoding="utf-8",
    )

    merged = await brain_router(config).get_brain_status()

    assert merged == {
        "status": "active",
        "trend": "--",
        "confidence": "--",
        "action": "--",
        "adx": None,
        "rsi": None,
        "rule_count": 0,
        "exit_management": EXIT_MANAGEMENT_HARD_15M,
        "brain_lifecycle": LIFECYCLE_IDLE,
        "total_trades": 12,
        "win_rate": 58.3,
        "current_capital": 11234.5,
    }

    (trading_dir / "statistics.json").unlink()
    defaults = await brain_router(config).get_brain_status()

    assert defaults == {
        "status": "active",
        "trend": "--",
        "confidence": "--",
        "action": "--",
        "adx": None,
        "rsi": None,
        "rule_count": 0,
        "exit_management": EXIT_MANAGEMENT_HARD_15M,
        "brain_lifecycle": LIFECYCLE_IDLE,
    }


async def test_get_brain_status_serves_cache_then_recomputes_after_ttl(tmp_path):
    config = hard_exit_config(tmp_path)
    trading_dir = tmp_path / "trading"
    trading_dir.mkdir()
    (trading_dir / "statistics.json").write_text(
        json.dumps({"total_trades": 7}), encoding="utf-8"
    )
    state = DashboardState()
    state.brain_rebuild_status = "updating"
    state.set_cached("brain_status", {"status": "active", "trend": "BULLISH"})

    cached = await brain_router(config, state=state).get_brain_status()

    assert cached == {
        "status": "active",
        "trend": "BULLISH",
        "brain_lifecycle": {**LIFECYCLE_IDLE, "status": "updating"},
    }

    state.cache_timestamps["brain_status"] = time.time() - 31
    expired = await brain_router(config, state=state).get_brain_status()

    assert expired == {
        "status": "active",
        "trend": "--",
        "confidence": "--",
        "action": "--",
        "adx": None,
        "rsi": None,
        "rule_count": 0,
        "exit_management": EXIT_MANAGEMENT_HARD_15M,
        "brain_lifecycle": {**LIFECYCLE_IDLE, "status": "updating"},
        "total_trades": 7,
        "win_rate": 0,
        "current_capital": 0,
    }


async def test_brain_status_carries_the_uncapped_active_rule_count(tmp_path):

    memory = vector_memory_double([], trade_count=0)
    memory.semantic_rule_count = 37

    status = await brain_router(hard_exit_config(tmp_path), vector_memory=memory).get_brain_status()

    assert status["rule_count"] == 37


def test_overview_rule_count_is_read_from_the_status_not_the_capped_list():
    source = (REPO_ROOT / "src/dashboard/static/main.js").read_text(encoding="utf-8")
    assert "status.rule_count" in source
    assert "/api/brain/rules" not in source

async def test_get_blocked_trades_returns_friction_report_and_query_bounds(tmp_path):

    vector_memory = MagicMock()
    vector_memory.get_blocked_trade_count.return_value = 3
    blocked_trades = [
        {
            "id": "blocked-1",
            "guard_type": "rr_minimum",
            "suggested_rr": 1.2,
            "required_rr": 1.5,
        }
    ]
    vector_memory.get_recent_blocked_trades.return_value = blocked_trades
    router = brain_router(hard_exit_config(tmp_path), vector_memory=vector_memory)

    result = await router.get_blocked_trades(limit=10, guard_type="rr_minimum")

    assert result == {
        "blocked_count": 3,
        "recent_count": 1,
        "window_hours": 168,
        "blocked_trades": blocked_trades,
    }
    vector_memory.get_recent_blocked_trades.assert_called_once_with(
        n=10000, guard_type="rr_minimum", max_age_hours=168
    )


async def test_decision_summary_top_rule_uses_only_rules_served_in_the_prompt(tmp_path):
    router = brain_router(hard_exit_config(tmp_path), vector_memory=MagicMock())
    router._build_vector_details_result = MagicMock(return_value={
        "experiences": [], "current_context": None, "experience_count": 0,
        "rule_count": 2, "confidence_stats": {},
    })
    router.get_active_rules = AsyncMock(return_value=[
        {"rule_id": "withheld", "text": "not in prompt", "prompt_included": False},
        {"rule_id": "served", "text": "in prompt", "prompt_included": True, "final_score": 80},
    ])
    router.get_blocked_trades = AsyncMock(return_value={
        "blocked_count": 0, "recent_count": 0, "window_hours": 168, "blocked_trades": [],
    })
    memory = await router._memory_summary(5, 5, 3)
    assert [rule["id"] for rule in memory["top_rules"]] == ["served"]


async def test_get_blocked_trades_without_memory_or_on_outage(tmp_path):
    config = hard_exit_config(tmp_path)

    assert await brain_router(config).get_blocked_trades() == {
        "blocked_count": 0,
        "recent_count": 0,
        "window_hours": 168,
        "blocked_trades": [],
    }

    broken_memory = MagicMock()
    broken_memory.get_recent_blocked_trades.side_effect = RuntimeError("chroma down")

    assert await brain_router(config, vector_memory=broken_memory).get_blocked_trades() == {
        "blocked_count": 0,
        "recent_count": 0,
        "window_hours": 168,
        "blocked_trades": [],
        "error": "Internal error",
    }


async def test_get_vector_details_sorts_by_pnl_confidence_and_falls_back_on_unknown_sort(tmp_path):
    legacy_pnl = [
        VectorSearchResult("low", "doc", 10.0, 0.0, 10.0, {"pnl_pct": "-1.0"}),
        VectorSearchResult("missing", "doc", 20.0, 0.0, 20.0, {"pnl_pct": None}),
        VectorSearchResult("high", "doc", 30.0, 0.0, 30.0, {"pnl_pct": "2.5"}),
    ]
    request = MagicMock()
    request.query_params = {"sort_by": "pnl", "order": "desc"}
    router = brain_router(
        hard_exit_config(tmp_path),
        vector_memory=vector_memory_double(legacy_pnl, trade_count=3),
    )

    result = await router.get_vector_details(request, query="BULLISH", limit=3)

    assert [item["id"] for item in result["experiences"]] == ["high", "missing", "low"]
    assert [item["similarity"] for item in result["experiences"]] == [None, None, None]
    assert [item["match_comparable"] for item in result["experiences"]] == [0, 0, 0]
    assert [item.id for item in legacy_pnl] == ["low", "missing", "high"]

    confidences = confidence_experiences()
    request = MagicMock()
    request.query_params = {"sort_by": "confidence", "order": "asc"}
    router = brain_router(
        hard_exit_config(tmp_path),
        vector_memory=vector_memory_double(confidences, trade_count=3),
    )

    sorted_asc = await router.get_vector_details(request, query="BULLISH", limit=3)

    assert [item["id"] for item in sorted_asc["experiences"]] == ["b", "c", "a"]

    request = MagicMock()
    request.query_params = {"sort_by": "bogus", "order": "sideways"}
    router = brain_router(
        hard_exit_config(tmp_path),
        vector_memory=vector_memory_double(confidence_experiences(), trade_count=3),
    )

    fallback = await router.get_vector_details(request, query="BULLISH", limit=3)

    assert [item["id"] for item in fallback["experiences"]] == ["a", "b", "c"]


async def test_get_vector_details_reports_evidence_gate_and_match_factors(tmp_path):
    vector_memory = vector_memory_double(
        [VectorSearchResult("x1", "doc", 90.0, 0.0, 90.0, {"outcome": "LOSS"})],
        trade_count=2,
    )
    vector_memory._build_match_factors.return_value = "ADX=26 | BB%B=0.40"
    request = MagicMock()
    request.query_params = {}
    router = brain_router(hard_exit_config(tmp_path), vector_memory=vector_memory)

    result = await router.get_vector_details(request, query="BULLISH", limit=5)

    assert result["evidence_gate"] == {"trade_count": 2, "min_trades": 3, "limited": True}
    assert result["experiences"][0]["match_factors"] == "ADX=26 | BB%B=0.40"
    vector_memory._build_match_factors.assert_called_once_with({"outcome": "LOSS"}, "BULLISH", None)


async def test_get_vector_details_without_query_context_skips_match_factors(tmp_path):
    vector_memory = vector_memory_double(
        [VectorSearchResult("x1", "doc", 0.0, 0.0, 0.0, {"outcome": "LOSS"})], trade_count=0
    )
    request = MagicMock()
    request.query_params = {}
    router = brain_router(hard_exit_config(tmp_path), vector_memory=vector_memory)

    result = await router.get_vector_details(request, query="", limit=5)

    assert result["current_context"] is None
    assert result["evidence_gate"] == {"trade_count": 0, "min_trades": 3, "limited": True}
    assert result["experiences"][0]["id"] == "x1"
    assert result["experiences"][0]["match_factors"] is None
    vector_memory._build_match_factors.assert_not_called()
    vector_memory.get_all_experiences.assert_called_once_with(
        limit=5, where={"outcome": {"$ne": "UPDATE"}}
    )


async def test_get_vector_details_store_scope_reads_the_store_without_recall(tmp_path):
    experiences = [
        VectorSearchResult("old", "doc", 0.0, 0.0, 0.0, {"outcome": "WIN", "timestamp": "2026-01-01T00:00:00Z"}),
        VectorSearchResult("new", "doc", 0.0, 0.0, 0.0, {"outcome": "LOSS", "timestamp": "2026-11-01T00:00:00Z"}),
    ]
    vector_memory = vector_memory_double(experiences, trade_count=120)
    request = MagicMock()
    request.query_params = {"scope": "store"}
    router = brain_router(hard_exit_config(tmp_path), vector_memory=vector_memory)

    result = await router.get_vector_details(request, limit=5)

    assert [item["id"] for item in result["experiences"]] == ["new", "old"]
    assert result["current_context"] is None
    vector_memory.retrieve_similar_experiences.assert_not_called()
    vector_memory.get_all_experiences.assert_called_once_with(
        limit=120, where={"outcome": {"$ne": "UPDATE"}}
    )


async def test_get_vector_details_ignores_an_unknown_scope(tmp_path):
    vector_memory = vector_memory_double([VectorSearchResult("a", "doc", 0.0, 0.0, 0.0, {})], trade_count=1)
    request = MagicMock()
    request.query_params = {"scope": "everything"}
    router = brain_router(hard_exit_config(tmp_path), vector_memory=vector_memory)

    await router.get_vector_details(request, query="BULLISH", limit=5)

    vector_memory.retrieve_similar_experiences.assert_called_once()
    assert vector_memory.retrieve_similar_experiences.call_args.kwargs["k"] == 25


async def test_get_vector_details_without_vector_memory_returns_empty_payload(tmp_path):
    request = MagicMock()
    request.query_params = {}
    router = brain_router(hard_exit_config(tmp_path))

    result = await router.get_vector_details(request, query="BULLISH", limit=5)

    assert result == {
        "experience_count": 0,
        "experiences": [],
        "confidence_stats": {},
        "adx_stats": {},
        "factor_stats": {},
        "rule_count": 0,
        "current_context": None,
        "evidence_gate": None,
    }


async def test_evidence_gate_opens_at_exactly_the_minimum_trade_count(tmp_path):
    vector_memory = vector_memory_double([], trade_count=3, min_trades=3)
    request = MagicMock()
    request.query_params = {}
    router = brain_router(hard_exit_config(tmp_path), vector_memory=vector_memory)

    open_gate = (await router.get_vector_details(request, query="BULLISH", limit=3))[
        "evidence_gate"
    ]
    vector_memory.trade_count = 2
    closed_gate = (await router.get_vector_details(request, query="BULLISH", limit=3))[
        "evidence_gate"
    ]

    assert open_gate == {"trade_count": 3, "min_trades": 3, "limited": False}
    assert closed_gate == {"trade_count": 2, "min_trades": 3, "limited": True}


@pytest.mark.parametrize(
    ("query", "limit", "expected_method", "expected_limit", "expected_entry"),
    [
        (None, 20, "recent", 20, POST_MORTEM_RECENT),
        (None, 500, "recent", 100, POST_MORTEM_RECENT),
        (None, 0, "recent", 1, POST_MORTEM_RECENT),
        (None, -5, "recent", 1, POST_MORTEM_RECENT),
        ("breakout", 20, "search", 20, POST_MORTEM_SEARCHED),
        ("  breakout ", 20, "search", 20, POST_MORTEM_SEARCHED),
        ("   ", 20, "recent", 20, POST_MORTEM_RECENT),
    ],
    ids=["recent", "clamped_high", "zero_limit_normalised", "negative_limit_normalised", "search", "search_stripped", "blank_query"],
)
async def test_get_post_mortems_dispatches_on_query_and_clamps_limit(
    tmp_path, query, limit, expected_method, expected_limit, expected_entry
):
    repository = MagicMock()
    repository.get_recent_post_mortems.return_value = [POST_MORTEM_RECENT]
    repository.search_post_mortems.return_value = [POST_MORTEM_SEARCHED]
    router = brain_router(make_config(DATA_DIR=str(tmp_path)), post_mortem_repo=repository)

    result = await router.get_post_mortems(q=query, limit=limit)

    assert result == {"count": 1, "post_mortems": [expected_entry]}
    if expected_method == "search":
        repository.search_post_mortems.assert_called_once_with("breakout", limit=expected_limit)
        repository.get_recent_post_mortems.assert_not_called()
    else:
        repository.get_recent_post_mortems.assert_called_once_with(limit=expected_limit)
        repository.search_post_mortems.assert_not_called()


async def test_get_post_mortems_reports_absent_repository_or_failure(tmp_path):
    config = hard_exit_config(tmp_path)

    assert await brain_router(config).get_post_mortems() == {"count": 0, "post_mortems": []}

    broken_repository = MagicMock()
    broken_repository.get_recent_post_mortems.side_effect = RuntimeError("DB locked")

    assert await brain_router(config, post_mortem_repo=broken_repository).get_post_mortems() == {
        "count": 0,
        "post_mortems": [],
        "error": "DB locked",
    }



async def test_get_statistics_defaults_reads_file_and_serves_cache(tmp_path):
    config = make_config(DATA_DIR=str(tmp_path), DEMO_QUOTE_CAPITAL=10000.0)
    state = DashboardState()
    router = performance_router(config, state)

    defaults = await router.get_statistics()

    assert without_last_updated(defaults) == DEFAULT_STATISTICS
    assert set(defaults) == set(DEFAULT_STATISTICS) | {"last_updated"}

    stats_path = tmp_path / "trading" / "statistics.json"
    stats_path.parent.mkdir()
    stats_path.write_text(
        json.dumps({"total_trades": 4, "win_rate": 25.0}), encoding="utf-8"
    )
    state.invalidate_cache("statistics")

    from_file = await router.get_statistics()

    assert from_file == {"total_trades": 4, "win_rate": 25.0}

    stats_path.unlink()

    assert await router.get_statistics() == from_file


async def test_get_statistics_reports_unreadable_file(tmp_path):
    stats_path = tmp_path / "trading" / "statistics.json"
    stats_path.parent.mkdir()
    stats_path.write_text("{not json", encoding="utf-8")
    router = performance_router(make_config(DATA_DIR=str(tmp_path)), DashboardState())

    assert await router.get_statistics() == {"error": "Failed to load stats"}


async def test_get_performance_history_builds_equity_curve_from_persistence(tmp_path):
    config = make_config(DATA_DIR=str(tmp_path), DEMO_QUOTE_CAPITAL=10000.0)
    state = DashboardState()
    persistence = MagicMock()
    persistence.load_trade_history.return_value = [
        {"timestamp": "2026-05-28T10:00:00+00:00", "action": "BUY", "price": 100.0},
        {
            "timestamp": "2026-05-28T12:00:00+00:00",
            "action": "CLOSE_LONG",
            "price": 103.0,
            "reasoning": "P&L: +3.0%",
        },
    ]

    result = await performance_router(config, state, persistence).get_performance_history()

    assert result["history"] == [
        {"time": "2026-05-28T10:00:00+00:00", "value": 10000.0, "action": "BUY", "price": 100.0},
        {
            "time": "2026-05-28T12:00:00+00:00",
            "value": 10300.0,
            "action": "CLOSE_LONG",
            "price": 103.0,
        },
    ]
    assert without_last_updated(result["stats"]) == DEFAULT_STATISTICS
    persistence.load_trade_history.assert_called_once_with()

    persistence.load_trade_history.return_value = [
        {"action": "CLOSE_LONG", "price": 50.0},
        {"action": "BUY", "price": 100.0},
        {"action": "HOLD", "price": 101.0},
        {"timestamp": "t2", "action": "CLOSE_LONG", "price": 103.0},
    ]
    state.invalidate_cache("performance_history")
    rerun_router = performance_router(config, state, persistence)
    skipped_actions = await rerun_router.get_performance_history()

    assert skipped_actions["history"] == [
        {"time": None, "value": 10000.0, "action": "BUY", "price": 100.0},
        {"time": "t2", "value": 10300.0, "action": "CLOSE_LONG", "price": 103.0},
    ]


async def test_get_performance_history_reports_persistence_failure(tmp_path):
    persistence = MagicMock()
    persistence.load_trade_history.side_effect = RuntimeError("disk gone")
    router = performance_router(
        make_config(DATA_DIR=str(tmp_path), DEMO_QUOTE_CAPITAL=10000.0),
        DashboardState(),
        persistence,
    )

    assert await router.get_performance_history() == {"error": "Failed to load trade history"}


class _PriceExchange:
    def __init__(self, rows=None, error=None):
        self.rows = rows or []
        self.error = error
        self.calls = []

    async def fetch_ohlcv(self, symbol, timeframe, limit=None):
        self.calls.append((symbol, timeframe, limit))
        if self.error is not None:
            raise self.error
        return self.rows


class _PriceExchangeManager:
    def __init__(self, exchange=None):
        self.exchange = exchange
        self.requests = []

    async def find_symbol_on(self, exchange_id, symbol):
        self.requests.append((exchange_id, symbol))
        return self.exchange


def price_candles(count=3):
    start = 1764547200000
    day = 86400000
    return [[start + index * day, 100.0 + index, 110.0 + index, 90.0 + index, 105.0 + index, 1000.0 + index] for index in range(count)]


def price_persistence(rows=None, side_effect=None):
    persistence = MagicMock()
    if side_effect is not None:
        persistence.load_trade_history.side_effect = side_effect
    else:
        persistence.load_trade_history.return_value = rows or []
    return persistence


async def test_get_price_chart_maps_candles_and_trade_markers(tmp_path):
    exchange = _PriceExchange(price_candles(3))
    persistence = price_persistence([
        {"timestamp": "2025-12-01T10:00:00+00:00", "action": "BUY", "price": 100.5},
        {"timestamp": "2025-12-02T10:00:00+00:00", "action": "CLOSE_LONG", "price": 106.0},
        {"timestamp": "2025-12-03T10:00:00+00:00", "action": "SHORT", "price": 107.0},
    ])
    router = performance_router(
        make_config(DATA_DIR=str(tmp_path), CRYPTO_PAIR="BTC/USDC"),
        DashboardState(),
        persistence,
        _PriceExchangeManager(exchange),
    )

    result = await router.get_price_chart("1d")

    assert result["pair"] == "BTC/USDC"
    assert result["timeframe"] == "1d"
    assert result["timeframes"] == ["1h", "4h", "1d"]
    assert result["days"] == 365
    assert result["available"] is True
    assert result["reason"] == ""
    assert [candle["c"] for candle in result["candles"]] == [105.0, 106.0, 107.0]
    assert exchange.calls == [("BTC/USDC", "1d", 365)]
    entry, close, short = result["trades"]
    assert entry == {
        "t": 1764583200000, "side": "LONG", "action": "BUY", "price": 100.5, "kind": "entry",
    }
    assert close["t"] == 1764669600000
    assert close["side"] == "LONG"
    assert close["action"] == "CLOSE_LONG"
    assert close["price"] == 106.0
    assert close["pnl_pct"] == pytest.approx(5.472636815920398)
    assert close["kind"] == "exit"
    assert short == {
        "t": 1764756000000, "side": "SHORT", "action": "SHORT", "price": 107.0, "kind": "entry",
    }


@pytest.mark.parametrize(
    ("configured", "requested", "frame", "limit", "days"),
    [
        ("4h", None, "4h", 540, 90),
        ("1h", None, "1h", 720, 30),
        ("15m", None, "1d", 365, 365),
        ("4h", "1h", "1h", 720, 30),
        ("4h", "5m", "4h", 540, 90),
    ],
)
async def test_get_price_chart_picks_the_candle_frame(tmp_path, configured, requested, frame, limit, days):
    exchange = _PriceExchange(price_candles(2))
    router = performance_router(
        make_config(DATA_DIR=str(tmp_path), CRYPTO_PAIR="BTC/USDC", TIMEFRAME=configured),
        DashboardState(),
        price_persistence(),
        _PriceExchangeManager(exchange),
    )

    result = await router.get_price_chart(requested)

    assert result["timeframe"] == frame
    assert result["days"] == days
    assert exchange.calls == [("BTC/USDC", frame, limit)]


async def test_get_price_chart_caches_each_frame_separately(tmp_path):
    exchange = _PriceExchange(price_candles(2))
    router = performance_router(
        make_config(DATA_DIR=str(tmp_path)), DashboardState(), price_persistence(), _PriceExchangeManager(exchange)
    )

    await router.get_price_chart("1h")
    await router.get_price_chart("1d")
    await router.get_price_chart("1h")

    assert [call[1] for call in exchange.calls] == ["1h", "1d"]


async def test_get_price_chart_cache_lives_one_analysis_interval(tmp_path, monkeypatch):
    exchange = _PriceExchange(price_candles(2))
    state = DashboardState()
    router = performance_router(
        make_config(DATA_DIR=str(tmp_path), TIMEFRAME="4h"), state, price_persistence(), _PriceExchangeManager(exchange)
    )
    clock = [1_000_000.0]
    monkeypatch.setattr("src.dashboard.dashboard_state.time.time", lambda: clock[0])

    await router.get_price_chart("1h")
    clock[0] += 4 * 3600 - 1
    await router.get_price_chart("1h")
    clock[0] += 2
    await router.get_price_chart("1h")

    assert len(exchange.calls) == 2


async def test_scheduling_the_next_analysis_drops_every_cached_price_frame(tmp_path):
    exchange = _PriceExchange(price_candles(2))
    state = DashboardState()
    router = performance_router(
        make_config(DATA_DIR=str(tmp_path)), state, price_persistence(), _PriceExchangeManager(exchange)
    )
    await router.get_price_chart("1h")
    await router.get_price_chart("1d")

    await state.update_next_check(datetime(2026, 12, 6, 8, tzinfo=timezone.utc))
    await router.get_price_chart("1h")
    await router.get_price_chart("1d")

    assert [call[1] for call in exchange.calls] == ["1h", "1d", "1h", "1d"]


def test_price_chart_refreshes_from_the_pushed_trading_view():
    stream_js = (STATIC_DIR / "modules" / "dashboard_stream.js").read_text(encoding="utf-8")
    price_js = (STATIC_DIR / "modules" / "price_chart.js").read_text(encoding="utf-8")
    assert "dashboard:view" in price_js
    assert "renderPriceChart" in price_js
    assert "fetch(" not in price_js
    assert "fetch(" not in stream_js
    assert "dashboard:invalidate" not in price_js
    assert "hoveredInfo" in price_js
    assert "'series-marker'" in price_js

async def test_get_price_chart_drops_trades_before_the_first_candle(tmp_path):
    exchange = _PriceExchange(price_candles(2))
    persistence = price_persistence([
        {"timestamp": "2020-01-01T00:00:00+00:00", "action": "BUY", "price": 90.0},
        {"timestamp": "2020-01-02T00:00:00+00:00", "action": "CLOSE_LONG", "price": 95.0},
    ])
    router = performance_router(
        make_config(DATA_DIR=str(tmp_path)), DashboardState(), persistence, _PriceExchangeManager(exchange)
    )

    result = await router.get_price_chart()

    assert result["trades"] == []


async def test_get_price_chart_reports_an_unavailable_exchange(tmp_path):
    router = performance_router(
        make_config(DATA_DIR=str(tmp_path)),
        DashboardState(),
        price_persistence(),
        _PriceExchangeManager(_PriceExchange(error=RuntimeError("binance down"))),
    )

    result = await router.get_price_chart()

    assert result["available"] is False
    assert result["reason"] == "Market data unavailable"
    assert result["candles"] == []


async def test_get_price_chart_without_an_exchange_manager(tmp_path):
    router = performance_router(make_config(DATA_DIR=str(tmp_path)), DashboardState(), price_persistence())

    result = await router.get_price_chart()

    assert result["available"] is False
    assert result["reason"] == "Exchange manager not available"


async def test_get_price_chart_caches_a_successful_payload(tmp_path):
    exchange = _PriceExchange(price_candles(2))
    state = DashboardState()
    router = performance_router(
        make_config(DATA_DIR=str(tmp_path)), state, price_persistence(), _PriceExchangeManager(exchange)
    )

    first = await router.get_price_chart()
    second = await router.get_price_chart()

    assert second == first
    assert len(exchange.calls) == 1


async def test_get_price_chart_does_not_cache_a_failure(tmp_path):
    failing = _PriceExchange(error=RuntimeError("binance down"))
    router = performance_router(
        make_config(DATA_DIR=str(tmp_path)),
        DashboardState(),
        price_persistence(),
        _PriceExchangeManager(failing),
    )

    await router.get_price_chart()
    await router.get_price_chart()

    assert len(failing.calls) == 2


def test_cache_policy_matrix_per_path_family(client):
    cases = (
        ("GET", "/main.js?v=5.0", 200, IMMUTABLE_BROWSER, IMMUTABLE_EDGE),
        ("GET", "/main.js", 200, ASSET_BROWSER, ASSET_EDGE),
        ("GET", "/main.js?v=", 200, ASSET_BROWSER, ASSET_EDGE),
        ("GET", "/css/does-not-exist.css", 404, ASSET_BROWSER, ASSET_EDGE),
        ("GET", "/", 200, SHELL_BROWSER, SHELL_EDGE),
        ("GET", "/index.html", 200, SHELL_BROWSER, SHELL_EDGE),
        ("GET", "/admin/", 200, NO_STORE_BROWSER, "no-store"),
        ("GET", "/api/does-not-exist", 404, API_BROWSER, API_EDGE),
        ("GET", "/api/brain/vectors", 200, API_BROWSER, API_EDGE),
        ("HEAD", "/api/brain/rules", 404, API_BROWSER, API_EDGE),
        ("GET", "/api/monitor/health", 200, API_BROWSER, API_EDGE),
        ("GET", "/api/performance/price", 200, "public, max-age=300", "public, max-age=300, stale-while-revalidate=60, stale-if-error=600"),
    )

    for method, path, status, browser_policy, edge_policy in cases:
        assert_cache_policy(
            client.request(method, path), status, browser_policy, edge_policy
        )


def test_no_store_endpoints_bypass_cache_and_omit_etag(client):
    cases = (
        ("GET", "/api/brain/vectors?query=btc&limit=50", 200),
        ("GET", "/api/brain/status", 200),
        ("GET", "/api/brain/position", 200),
    )

    for method, path, status in cases:
        response = client.request(method, path)
        assert_cache_policy(response, status, NO_STORE_BROWSER, "no-store")
        assert response.headers.get("ETag") is None


def test_cacheable_api_emits_etag_and_honours_conditionals(client):
    first = client.get("/api/brain/rules")
    etag = first.headers["ETag"]

    assert first.status_code == 200
    assert etag.startswith('W/"')
    assert client.get("/api/brain/rules").headers["ETag"] == etag
    assert client.get("/api/brain/rules", headers={"If-None-Match": etag}).status_code == 304

    listed = client.get("/api/brain/rules", headers={"If-None-Match": f'W/"other", {etag}'})

    assert listed.status_code == 304
    assert listed.headers["ETag"] == etag
    assert listed.headers.get("Content-Length") is None
    assert client.get("/api/brain/rules", headers={"If-None-Match": "*"}).status_code == 304
    assert (
        client.get("/api/brain/rules", headers={"If-None-Match": 'W/"other"'}).status_code == 200
    )


def test_security_headers_are_set_and_hsts_only_when_tls_is_forwarded(client):
    plain = client.get("/api/does-not-exist")

    assert plain.headers["X-Content-Type-Options"] == "nosniff"
    assert plain.headers["X-Frame-Options"] == "DENY"
    assert plain.headers["X-XSS-Protection"] == "1; mode=block"
    assert plain.headers["Referrer-Policy"] == "strict-origin-when-cross-origin"
    assert plain.headers["Permissions-Policy"] == "geolocation=(), microphone=(), camera=()"
    assert plain.headers["Content-Security-Policy"].startswith(
        "default-src 'self'; frame-ancestors 'none';"
    )
    assert plain.headers.get("Strict-Transport-Security") is None

    proxied = client.get("/api/does-not-exist", headers={"x-forwarded-proto": "https"})

    assert proxied.headers["Strict-Transport-Security"] == "max-age=31536000; includeSubDomains"


def _script_sources(csp: str) -> list[str]:

    directive = next(
        (part for part in csp.split(";") if part.strip().lower().startswith("script-src")),
        "",
    )
    return directive.split()[1:]


def _inline_script_allowed(sources: list[str]) -> bool:
    return any(
        source in ("'unsafe-inline'", "https://cdn.jsdelivr.net", "https://unpkg.com")
        for source in sources
    )


@pytest.mark.parametrize(
    "csp, allowed",
    [
        ("script-src 'unsafe-inline'", True),
        ("script-src https://cdn.jsdelivr.net", True),
        ("script-src https://unpkg.com", True),
        ("script-src 'unsafe-inline'.evil.example", False),
        ("script-src https://evil.example/'unsafe-inline'", False),
        ("default-src 'unsafe-inline'; script-src 'self'", False),
    ],
)
def test_inline_script_matcher_accepts_the_allowed_origins_and_rejects_lookalikes(csp: str, allowed: bool) -> None:

    assert _inline_script_allowed(_script_sources(csp)) is allowed


def test_served_csp_allows_the_dashboard_scripts_and_no_wildcard(client):

    csp = client.get("/api/does-not-exist").headers["Content-Security-Policy"]
    sources = _script_sources(csp)

    assert _inline_script_allowed(sources) is True
    assert "https://cdn.jsdelivr.net" in sources
    assert "https://unpkg.com" in sources
    assert "https://cdn.tailwindcss.com" not in sources
    assert "'unsafe-inline'" not in sources
    assert "*" not in sources
    assert "default-src 'self'" in csp
    assert "frame-ancestors 'none'" in csp


def test_admin_page_is_the_settings_desk(client):

    page = client.get("/admin/")

    assert page.status_code == 200
    assert "Settings &amp; docs" in page.text
    assert "admin.js" in page.text
    assert "admin.css" in page.text
    assert 'id="settings-restart"' in page.text
    assert "onclick=" not in page.text
    assert client.get("/api/admin/health").status_code == 404
    assert client.get("/api/monitor/github_activity").status_code == 404


def test_settings_api_is_no_store_and_docs_assets_are_served(client):

    status = client.get("/api/settings/status")

    assert status.status_code == 200
    assert status.json()["local"] is False
    assert "no-store" in status.headers["Cache-Control"]
    asset = client.get("/docs-assets/dashboard-overview.webp")
    assert asset.status_code == 200
    assert asset.headers["Content-Type"].startswith("image/")


def test_rate_limit_window_blocks_api_clients_and_exempts_static(client, dashboard_server):
    request_counts = dashboard_server.app.state.request_counts
    request_counts["testclient"] = [time.monotonic()] * 300

    blocked = client.get("/api/does-not-exist")

    assert blocked.status_code == 429
    assert blocked.json() == {"error": "Rate limit exceeded. Try again later."}
    assert client.get("/main.js").status_code == 200

    request_counts["testclient"] = [time.monotonic() - 61] * 300

    assert client.get("/api/does-not-exist").status_code == 404


def test_resolve_client_ip_unwraps_the_tunnel_only_from_loopback():
    assert resolve_client_ip("127.0.0.1", "203.0.113.7") == "203.0.113.7"
    assert resolve_client_ip("::1", "203.0.113.7") == "203.0.113.7"
    assert resolve_client_ip("192.168.100.5", "203.0.113.7") == "192.168.100.5"
    assert resolve_client_ip("127.0.0.1", "") == "127.0.0.1"


def test_tunnel_visitors_get_separate_rate_limit_buckets(dashboard_server):
    with TestClient(dashboard_server.app, client=("127.0.0.1", 50000)) as tunnel_client:
        request_counts = dashboard_server.app.state.request_counts
        request_counts["203.0.113.7"] = [time.monotonic()] * 300

        blocked = tunnel_client.get(
            "/api/does-not-exist", headers={"cf-connecting-ip": "203.0.113.7"}
        )
        allowed = tunnel_client.get(
            "/api/does-not-exist", headers={"cf-connecting-ip": "198.51.100.9"}
        )

        assert blocked.status_code == 429
        assert allowed.status_code == 404


def test_connection_manager_counts_tunnel_visitors_by_forwarded_ip():
    manager = ConnectionManager(max_per_ip=1)
    first = MagicMock()
    first.client = SimpleNamespace(host="127.0.0.1")
    first.headers = {"cf-connecting-ip": "203.0.113.7"}
    first.accept = AsyncMock()
    first.close = AsyncMock()
    second = MagicMock()
    second.client = SimpleNamespace(host="127.0.0.1")
    second.headers = {"cf-connecting-ip": "203.0.113.7"}
    second.accept = AsyncMock()
    second.close = AsyncMock()

    assert asyncio.run(manager.connect(first)) is True
    assert asyncio.run(manager.connect(second)) is False
    assert manager.ip_counts == {"203.0.113.7": 1}


def test_write_requests_use_a_separate_rate_limit_bucket(client, dashboard_server):
    request_counts = dashboard_server.app.state.request_counts
    request_counts["testclient#write"] = [time.monotonic()] * 30

    blocked = client.post("/api/brain/refresh")

    assert blocked.status_code == 429
    assert blocked.json() == {"error": "Rate limit exceeded. Try again later."}
    assert "retry-after" in blocked.headers
    assert client.get("/api/does-not-exist").status_code == 404


def test_saturated_heavy_endpoints_shed_load_without_touching_light_routes(
    client, dashboard_server
):
    heavy_requests = dashboard_server.app.state.heavy_requests
    heavy_requests["active"] = 50
    try:
        blocked = client.get("/api/brain/status")

        assert blocked.status_code == 503
        assert blocked.headers["retry-after"] == "1"
        assert client.get("/api/does-not-exist").status_code == 404
    finally:
        heavy_requests["active"] = 0


def test_heavy_endpoint_timeout_answers_504(client, dashboard_server):
    heavy_requests = dashboard_server.app.state.heavy_requests
    heavy_requests["timeout_s"] = 0
    try:
        timed_out = client.get("/api/brain/status")

        assert timed_out.status_code == 504
        assert heavy_requests["active"] == 0
    finally:
        heavy_requests["timeout_s"] = 20.0


def test_heavy_endpoint_timeout_cancels_a_slow_handler():
    app = FastAPI()
    heavy_requests = DashboardServer._register_concurrency_middleware(app)

    @app.get("/api/brain/slow")
    async def slow_handler():
        await asyncio.sleep(0.2)
        return {"status": "done"}

    heavy_requests["timeout_s"] = 0.01
    with TestClient(app) as slow_client:
        timed_out = slow_client.get("/api/brain/slow")

    assert timed_out.status_code == 504
    assert heavy_requests["active"] == 0


def test_the_settings_desk_page_is_never_cached():
    assert DashboardServer._page_cache_policies("/admin/") == (NO_STORE_BROWSER, "no-store")
    assert DashboardServer._page_cache_policies("/admin") == (NO_STORE_BROWSER, "no-store")
    assert DashboardServer._page_cache_policies("/admin/index.html") == (NO_STORE_BROWSER, "no-store")
    assert DashboardServer._page_cache_policies("/") == (SHELL_BROWSER, SHELL_EDGE)


def test_api_cache_policy_matrix_maps_each_endpoint_family():
    assert DashboardServer._api_cache_policies("/api/brain/vectors", {"query": "btc"}) == (
        NO_STORE_BROWSER,
        "no-store",
    )
    assert DashboardServer._api_cache_policies("/api/brain/vectors", {}) == (API_BROWSER, API_EDGE)
    assert DashboardServer._api_cache_policies("/api/monitor/health", {}) == (API_BROWSER, API_EDGE)
    assert DashboardServer._api_cache_policies("/api/status/countdown", {}) == (
        "public, max-age=5",
        "public, max-age=15, stale-while-revalidate=10, stale-if-error=60",
    )
    assert DashboardServer._api_cache_policies("/api/status/state", {}) == (
        NO_STORE_BROWSER,
        "no-store",
    )


def test_status_state_reports_unavailable_without_a_provider(client):
    response = client.get("/api/status/state")

    assert response.status_code == 200
    assert response.json() == {"available": False}


def test_status_state_returns_the_lifecycle_snapshot(client, dashboard_server):
    dashboard_server.markets[0].dashboard_state.lifecycle_provider = lambda: {
        "cycle": {"state": "confirmed"},
        "position": {"phase": "flat"},
    }

    response = client.get("/api/status/state")

    assert response.status_code == 200
    body = response.json()
    assert body["available"] is True
    assert body["cycle"]["state"] == "confirmed"
    assert body["position"]["phase"] == "flat"
    assert response.headers["Cache-Control"] == NO_STORE_BROWSER


def test_position_payload_embeds_the_lifecycle_snapshot(client, dashboard_server):
    dashboard_server.markets[0].dashboard_state.lifecycle_provider = lambda: {
        "position": {"phase": "flat", "label": "Flat"}
    }

    body = client.get("/api/brain/position").json()

    assert body["lifecycle"]["available"] is True
    assert body["lifecycle"]["position"]["phase"] == "flat"


def test_index_html_exposes_lifecycle_risk_and_decision_bindings():
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    for element_id in (
        "brain-lifecycle-badge",
        "stream-banner",
        "state-strip",
        "state-cycle",
        "state-position",
        "state-proof",
        "portfolio-kpis",
        "panel-markets",
        "markets-body",
        "market-picker",
        "selected-market-name",
        "panel-market-detail",
        "panel-performance",
        "stats-dashboard",
        "stats-equity-chart",
        "stats-drawdown-chart",
        "stats-trades-body",
        "tab-overview",
        "panel-decision",
        "decision-verdict",
        "decision-context",
        "decision-meta",
        "panel-news",
        "news-content",
        "panel-memory",
        "memory-meta",
        "vector-content",
        "panel-lessons",
        "lessons-meta",
        "lessons-body",
        "post-mortem-content",
        "pm-search-input",
        "pm-search-btn",
        "lessons-view-toggle",
        "panel-rules",
        "rules-content",
        "panel-friction",
        "friction-content",
        "panel-price-chart",
        "price-chart",
        "price-chart-legend",
        "price-chart-meta",
        "decision-line",
        "panel-position",
        "position-content",
        "tab-model",
        "prompt-viewer",
        "response-viewer",
    ):
        assert f'id="{element_id}"' in html, element_id
    for retired in (
        'id="decision-chain"',
        'id="nav-memory"',
        'id="tab-memory"',
        'id="panel-vectors"',
        'id="nav-journal"',
        'id="tab-journal"',
        'id="panel-post-mortems"',
        'id="panel-visuals"',
        'id="analysis-chart"',
        'id="nav-stats"',
        'id="tab-stats"',
        'id="nav-news"',
        'id="tab-news"',
        'id="market-bar"',
        'id="stats-summary"',
        'id="stats-pairs-body"',
        'id="stats-retry"',
        'id="performance-chart"',
        'id="risk-policy-strip"',
        'id="overview-sl-policy"',
        'id="overview-tp-policy"',
        "Chart (for you",
        "Hollow dot",
        "Trade Journal",
        "Memory Bank",
        'id="tab-prompt"',
        'id="tab-response"',
        'id="tab-market"',
        "adsbygoogle",
        "apexcharts",
        "NEURAL ENGINE",
        "donation-block",
        "supporter-banner",
        "Live Dashboard",
    ):
        assert retired not in html, retired
    assert "Last decision" in html
    assert "Lessons" in html
    assert "Documentation" in html
    assert "<h3>Position</h3>" in html
    assert "Market Data" not in html
    assert "Visual Cortex Input" not in html
    assert "vis-network" not in html
    assert "synapse-network" not in html
    assert "main.js?v=" in html

def test_the_documentation_link_sits_above_the_dashboard_tabs():
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")

    link = html.index('href="/admin/#docs/docs"')
    overview = html.index('data-target="tab-overview"')

    assert link < overview
    assert 'class="tab-btn sidebar-docs"' in html
    assert 'class="sidebar-docs-nav"' in html


def test_the_market_switcher_is_shared_outside_the_trading_tab():
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")

    switcher = html.index('id="market-switcher"')
    picker = html.index('id="market-picker"')
    overview = html.index('id="tab-overview"')

    assert switcher < picker < overview


def test_dashboard_scripts_reference_the_new_bindings():
    main_js = (STATIC_DIR / "main.js").read_text(encoding="utf-8")
    stream_js = (STATIC_DIR / "modules" / "dashboard_stream.js").read_text(encoding="utf-8")
    position_js = (STATIC_DIR / "modules" / "position_panel.js").read_text(encoding="utf-8")
    rules_js = (STATIC_DIR / "modules" / "rules_panel.js").read_text(encoding="utf-8")
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    for reference in (
        "brain-lifecycle-badge",
        "decision_panel.js",
        "initDecisionPanel",
        "lessons_panel.js",
        "initLessonsPanel",
        "vector_panel.js",
        "initVectorPanel",
        "rules_panel.js",
        "initRulesPanel",
        "lifecycle_panel.js",
        "updateLifecyclePanel",
        "portfolio_panel.js",
        "initPortfolioPanel",
        "dashboard_stream.js",
        "initDashboardStream",
    ):
        assert reference in main_js, reference
    assert "rules_panel.js?v=2.0" in main_js
    assert "brak potwierdzenia statystycznego — nie trafia do promptu" in rules_js
    assert "poza zakresem — nie trafia do promptu" in rules_js
    assert "rule.prompt_exclusion === 'evidence'" in rules_js
    assert "rule.prompt_exclusion === 'scope'" in rules_js
    assert "rule.prompt_exclusion === 'limit'" in rules_js
    assert "rule.prompt_exclusion === 'budget'" in rules_js
    assert 'main.js?v=10.7' in html
    assert 'markets.css?v=2.3' in html
    assert "WebSocket(" in stream_js
    assert "fetch(" not in stream_js
    assert "bootstrap" in stream_js and "portfolio" in stream_js and "query_result" in stream_js
    assert "dashboard:market" in position_js
    assert "age_seconds" in position_js
    assert "gauge-label gauge-label--" in position_js
    for marker in ("Bot SL", "Entry", "TP", "Current"):
        assert f"label: '{marker}'" in position_js
    assert "Venue backstop" in position_js
    assert "Entry R:R" in position_js
    assert "Number.isFinite(data.venue_stop_price)" in position_js
    assert "gaugeScale" in position_js
    assert "hasGaugeRange" not in position_js
    assert "calculateGaugePosition" not in position_js
    assert "unrealized_pnl_quote" in position_js
    assert "calculatePnL" not in position_js
    assert "initSynapseNetwork" not in main_js
    assert "synapse_viewer.js" not in main_js
    assert "decision_pathways_panel.js" not in main_js
    assert "updateDecisionPathways" not in main_js
    assert "post_mortem_panel.js" not in main_js
    assert "updatePostMortemData" not in main_js
    assert not (STATIC_DIR / "modules" / "post_mortem_panel.js").exists()
    for asset in STATIC_DIR.rglob("*"):
        if asset.suffix in (".js", ".html", ".css"):
            source = asset.read_text(encoding="utf-8")
            assert "initSynapseNetwork" not in source
            assert "synapse_viewer.js" not in source
            assert "decision_pathways_panel.js" not in source
            assert "vis-network" not in source
            assert "post_mortem_panel.js" not in source
            assert "updatePostMortemData" not in source
            assert "decision-chain" not in source
    for module in (STATIC_DIR / "modules").glob("*.js"):
        source = module.read_text(encoding="utf-8")
        assert "fetch(" not in source, module.name
        assert "XMLHttpRequest" not in source, module.name
        assert "EventSource" not in source, module.name

def test_memory_panel_labels_context_sources_and_keeps_match_sortable():
    source = (STATIC_DIR / "modules" / "vector_panel.js").read_text(encoding="utf-8")

    assert "const currentSort = {\n    by: 'similarity'," in source
    assert "showAll = true;" not in source
    assert "sortHeader('similarity', 'Match'," in source
    assert "seq !== requestSeq" in source
    assert 'aria-sort="descending" title="Share' not in source
    assert "headerText.includes(keyword.label)" not in source
    for label in (
        "Trend ${trend[1]}",
        "MACD ${macd[1]}",
        "RSI ${rsi[1]}",
        "Sentiment ${sentiment[1]}",
    ):
        assert label in source


def test_the_live_channel_owns_the_connection_badge_and_always_reconnects():
    main_js = (STATIC_DIR / "main.js").read_text(encoding="utf-8")
    stream_js = (STATIC_DIR / "modules" / "dashboard_stream.js").read_text(encoding="utf-8")
    assert "connection-status" not in main_js
    assert "connection-status" in stream_js
    assert "maxReconnectAttempts" not in stream_js
    assert "/api/status/countdown" not in stream_js
    assert "scheduleReconnect" in stream_js
    assert "state.connected = true" in stream_js
    assert "setInterval(updateCountdown" in stream_js

def test_public_shell_carries_no_decorative_emoji():
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")

    assert not re.search("[\u2600-\u27bf\U0001f300-\U0001faff]", html)


def test_only_the_price_chart_keeps_the_tradingview_logo():
    stats_js = (STATIC_DIR / "modules" / "statistics_panel.js").read_text(encoding="utf-8")
    price_js = (STATIC_DIR / "modules" / "price_chart.js").read_text(encoding="utf-8")
    assert "attributionLogo: false" in stats_js
    assert "attributionLogo" not in price_js

def test_price_chart_ships_the_measure_toolbar():
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    price_js = (STATIC_DIR / "modules" / "price_chart.js").read_text(encoding="utf-8")

    for tool in ("measure", "level", "clear", "grid", "png"):
        assert f'data-chart-tool="{tool}"' in html
    for api in (
        "createPriceLine",
        "removePriceLine",
        "takeScreenshot",
        "coordinateToPrice",
        "coordinateToLogical",
        "coordinateToTime",
        "handleScroll",
        "localStorage",
    ):
        assert api in price_js
    assert "semantic-signal-levels" in price_js


def test_both_charts_use_lightweight_charts_and_apexcharts_is_gone():
    stats_js = (STATIC_DIR / "modules" / "statistics_panel.js").read_text(encoding="utf-8")
    price_js = (STATIC_DIR / "modules" / "price_chart.js").read_text(encoding="utf-8")
    for source in (stats_js, price_js):
        assert "window.LightweightCharts" in source
        assert "ApexCharts" not in source
    assert "BaselineSeries" in stats_js
    for asset in STATIC_DIR.rglob("*"):
        if asset.suffix in (".js", ".html", ".css") and asset.name != "landing.html":
            assert "apexcharts" not in asset.read_text(encoding="utf-8").lower()

def test_main_js_binds_only_element_ids_present_in_the_html_shell():
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    main_js = (STATIC_DIR / "main.js").read_text(encoding="utf-8")

    bound_ids = set(re.findall(r"getElementById\(\s*['\"]([\w-]+)['\"]\s*\)", main_js))
    unbound_ids = [
        element_id for element_id in sorted(bound_ids) if f'id="{element_id}"' not in html
    ]

    assert bound_ids
    assert unbound_ids == []

def test_the_public_console_socket_respects_the_per_ip_connection_limit():

    app = FastAPI()
    app.include_router(
        ConsoleRouter(
            buffer=ConsoleBuffer(),
            log_stream_handler=LogStreamHandler(max_queue_size=10),
            logger=MagicMock(),
            connection_manager=ConnectionManager(max_connections=10, max_per_ip=2),
        ).router
    )
    client = TestClient(app)

    with ExitStack() as stack:
        stack.enter_context(client.websocket_connect("/api/console/live"))
        stack.enter_context(client.websocket_connect("/api/console/live"))
        with pytest.raises(WebSocketDisconnect) as rejected:
            with client.websocket_connect("/api/console/live"):
                pass

    assert (rejected.value.code, rejected.value.reason) == (1008, "Rate limit exceeded")


async def test_get_vector_details_ranks_by_condition_match_when_available(tmp_path):
    experiences = [
        VectorSearchResult("low", "doc", 90.0, 0.0, 90.0, {"outcome": "WIN"}),
        VectorSearchResult("high", "doc", 80.0, 0.0, 80.0, {"outcome": "LOSS"}),
    ]
    memory = vector_memory_double(experiences, trade_count=2)
    memory.condition_match_detail.side_effect = (
        lambda meta, *_: (20.0, 2, 8) if meta["outcome"] == "WIN" else (90.0, 7, 8)
    )
    request = MagicMock()
    request.query_params = {"sort_by": "similarity", "order": "desc"}
    router = brain_router(hard_exit_config(tmp_path), vector_memory=memory)

    result = await router.get_vector_details(request, query="BEARISH", limit=2)

    assert [item["id"] for item in result["experiences"]] == ["high", "low"]
    assert [item["similarity"] for item in result["experiences"]] == [90.0, 20.0]
    assert [item["match_matched"] for item in result["experiences"]] == [7, 2]
    assert [item["match_comparable"] for item in result["experiences"]] == [8, 8]


class _FakeSocket:
    def __init__(self) -> None:
        self.client = SimpleNamespace(host="198.51.100.7")
        self.headers = {}
        self.sent = []
        self.closed = None

    async def accept(self) -> None:
        return None

    async def close(self, code=None, reason=None) -> None:
        self.closed = (code, reason)

    async def send_text(self, text) -> None:
        self.sent.append(json.loads(text))


async def test_concurrent_sends_share_one_per_connection_lock():
    manager = ConnectionManager()
    socket = _FakeSocket()
    await manager.connect(socket)

    await asyncio.gather(
        manager.send(socket, {"n": 1}),
        manager.send(socket, {"n": 2}),
        manager.send(socket, {"n": 3}),
    )

    assert [message["n"] for message in socket.sent] == [1, 2, 3]


def test_removed_brain_endpoints_are_gone(client):
    assert client.get("/api/brain/refresh-price").status_code == 404
    assert client.post("/api/brain/refresh").status_code in (404, 405)


def test_websocket_sends_the_pushed_dashboard_state_on_connect(client):
    with client.websocket_connect("/ws?tab=trading&frame=1h") as socket:
        messages = [socket.receive_json() for _ in range(4)]
    assert [message["type"] for message in messages] == ["bootstrap", "portfolio", "market", "view"]
    bootstrap, portfolio, market, view = (message["data"] for message in messages)
    assert bootstrap["tab"] == "trading"
    assert bootstrap["frame"] == "1h"
    assert bootstrap["markets"][0]["market_id"] == market["market_id"]
    assert portfolio["totals"]["market_count"] == 1
    assert "markets" in portfolio and isinstance(portfolio["markets"], list)
    assert view["view"] == "trading"
    assert "price_chart" in view and "account" in view and "costs" in view


def test_websocket_rebuilds_the_view_on_select(client):
    with client.websocket_connect("/ws?tab=trading&frame=1h") as socket:
        bootstrap = socket.receive_json()["data"]
        for _ in range(3):
            socket.receive_json()
        socket.send_json({"type": "select", "tab": "brain", "market": bootstrap["market_id"], "frame": "4h"})
        selection, market, view = (socket.receive_json() for _ in range(3))
    assert selection["type"] == "selection"
    assert selection["data"] == {"tab": "brain", "market_id": bootstrap["market_id"], "frame": "4h"}
    assert market["type"] == "market"
    assert view["type"] == "view"
    assert view["data"]["view"] == "brain"
    assert "decision" in view["data"] and "news" in view["data"]


def test_websocket_ignores_unrelated_client_messages_and_answers_queries(client):
    with client.websocket_connect("/ws?tab=trading") as socket:
        for _ in range(4):
            socket.receive_json()
        socket.send_text("not-json")
        socket.send_json({"type": "attack"})
        socket.send_json({"type": "query", "request_id": "q1", "panel": "post_mortems", "params": {"limit": 2}})
        answer = socket.receive_json()
    assert answer["type"] == "query_result"
    assert answer["data"]["request_id"] == "q1"
    assert answer["data"]["panel"] == "post_mortems"


def test_every_shared_module_import_uses_the_same_version_as_the_shell():
    pattern = r"from '\./(?:modules/)?([a-z0-9_]+\.js)\?v=([0-9.]+)'"
    shell_versions = dict(re.findall(pattern, (STATIC_DIR / "main.js").read_text(encoding="utf-8")))
    for module in (STATIC_DIR / "modules").glob("*.js"):
        for name, version in re.findall(pattern, module.read_text(encoding="utf-8")):
            if name in shell_versions:
                assert version == shell_versions[name], f"{module.name} imports {name} v{version}, shell has v{shell_versions[name]}"
