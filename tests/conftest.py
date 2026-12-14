

from __future__ import annotations

import os
import re
import tempfile
import zlib
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import psutil
import pytest

from src.utils.timeframe_validator import TimeframeValidator

_WORKER_MEMORY_GB = 1.5


def pytest_xdist_auto_num_workers(config: pytest.Config) -> int:
    half = max(1, (os.cpu_count() or 1) // 2)
    available_gb = psutil.virtual_memory().available / 2**30
    return max(1, min(half, int(available_gb // _WORKER_MEMORY_GB)))

PRODUCTION_DEFAULTS: dict[str, Any] = {
    "PROVIDER": "googleai",
    "CUSTOM_PROTOCOL": "openai",
    "CUSTOM_BASE_URL": "",
    "CUSTOM_MODEL": "",
    "CUSTOM_API_KEY": "",
    "OPENROUTER_BASE_URL": "https://openrouter.ai/api/v1",
    "OPENROUTER_BASE_MODEL": "google/gemini-3-flash-preview",
    "DEEPSEEK_API_KEY": "test-deepseek-key",
    "DEEPSEEK_BASE_URL": "https://api.deepseek.com",
    "DEEPSEEK_MODEL": "deepseek-flash",
    "OPENCODE_API_KEY": "test-opencode-key",
    "OPENCODE_BASE_URL": "https://opencode.ai/inference/go/openai/v1",
    "OPENCODE_MODEL": "deepseek-v4.1-flash",
    "COMMANDCODE_API_KEY": "test-commandcode-key",
    "COMMANDCODE_BASE_URL": "https://api.commandcode.ai/provider/v1",
    "COMMANDCODE_MODEL": "deepseek/deepseek-v4.1-flash",
    "META_AI_API_KEY": "test-meta-key",
    "META_BASE_URL": "https://api.meta.ai/v1",
    "META_MODEL": "muse-ember-1.1",
    "GOOGLE_STUDIO_API_KEY": "test-google-key",
    "GOOGLE_STUDIO_MODEL": "gemini-3.8-flash",
    "MODEL_VERBOSITY": "high",
    "BRAIN_MAX_TOKENS": 50000,
    "PROMPT_MAX_TOKENS": 100000,
    "PROMPT_SAFETY_MARGIN_PERCENT": 10,
    "MODEL_CONTEXT_WINDOWS": {
        "deepseek/deepseek-flash": 1000000,
        "googleai/gemini-3.8-flash": 1048576,
        "openrouter/google/gemini-3-flash-preview": 1048576,
        "openrouter/deepseek/deepseek-v4.1-flash": 1048576,
        "opencode/deepseek-v4.1-flash": 1000000,
        "commandcode/deepseek/deepseek-v4.1-flash": 1000000,
        "meta/muse-ember-1.1": 1048576,
    },
    "LOGGER_DEBUG": False,
    "CRYPTO_PAIR": "BTC/USDT",
    "DISCORD_BOT_ENABLED": False,
    "MAIN_CHANNEL_ID": 0,
    "BOT_TOKEN_DISCORD": "",
    "TIMEFRAME": "1h",
    "CANDLE_LIMIT": 999,
    "AI_CHART_CANDLE_LIMIT": 200,
    "MARKET_TYPE": "spot",
    "ENTRY_ORDER_TYPE": "market",
    "INCLUDE_COIN_DESCRIPTION": False,
    "DEBUG_SAVE_CHARTS": False,
    "DEBUG_CHART_SAVE_PATH": "test_images",
    "LOG_DIR": "logs",
    "DATA_DIR": "data",
    "DASHBOARD_ENABLED": True,
    "DASHBOARD_HOST": "0.0.0.0",
    "DASHBOARD_PORT": 8000,
    "DASHBOARD_ENABLE_CORS": False,
    "DASHBOARD_CORS_ORIGINS": [],
    "RESEARCH_TEAM_ENABLED": False,
    "SOCIAL_SENTIMENT_ENABLED": False,
    "RAG_UPDATE_INTERVAL_HOURS": 4,
    "RAG_MARKET_OVERVIEW_MAX_AGE_HOURS": 24,
    "RAG_MARKET_OVERVIEW_READ_MAX_AGE_HOURS": 1,
    "RAG_NEWS_LIMIT": 5,
    "RAG_ARTICLE_MAX_TOKENS": 1000,
    "RAG_NEWS_MAX_CHARS": 24000,
    "RAG_NEWS_FETCH_TIMEOUT": 20,
    "RAG_NEWS_ENRICH_TIMEOUT": 120,
    "RAG_UPDATE_TIMEOUT": 180,
    "RAG_NEWS_SOURCES": None,
    "RAG_NEWS_SOURCE_WEIGHTS": {
        "coindesk": 1.0,
        "cointelegraph": 1.0,
        "decrypt": 0.9,
        "cryptoslate": 0.8,
    },
    "SUPPORTED_EXCHANGES": ["binance", "kucoin", "gateio"],
    "MARKET_REFRESH_HOURS": 24,
    "TRANSACTION_FEE_PERCENT": 0.00075,
    "DEMO_QUOTE_CAPITAL": 10000.0,
    "MAX_POSITION_SIZE": 0.10,
    "MIN_RR_ENTRY": 1.0,
    "POSITION_SIZE_FALLBACK_LOW": 0.01,
    "POSITION_SIZE_FALLBACK_MEDIUM": 0.02,
    "POSITION_SIZE_FALLBACK_HIGH": 0.03,
    "SL_TIGHTENING_SCALPING": 0.25,
    "SL_TIGHTENING_INTRADAY": 0.20,
    "SL_TIGHTENING_SWING": 0.15,
    "SL_TIGHTENING_POSITION": 0.10,
    "SL_TIGHTENING_FLOOR": 0.05,
    "SL_TIGHTENING_CEILING": 0.40,
    "SL_TIGHTENING_MIN_SAMPLES": 10,
    "SL_BREAKEVEN_PROGRESS": 0.5,
    "STOP_LOSS_TYPE": "soft",
    "TAKE_PROFIT_TYPE": "soft",
    "EXECUTOR_API_ENABLED": False,
    "EXECUTOR_API_URL": "http://127.0.0.1:9199/decision",
    "EXECUTOR_VERDICT_PATH": "data/trading/executor_verdicts.jsonl",
    "EXECUTOR_EXIT_PATH": "data/trading/executor_exits.jsonl",
    "EXECUTOR_MAX_POSITION_USDC": 0.0,
    "EXCHANGE_SANDBOX": False,
    "REFERENCE_EXIT_CHECK_SECONDS": 10.0,
    "TIMEZONE": "",
    "FILE_MESSAGE_EXPIRY": 604800,
    "EMBEDDING_BACKEND": "torch",
    "EMBEDDING_ONNX_DIR": "data/models/bge-base-en-v1.5-onnx",
}


def verified_market_evidence(price: float = 84500.0) -> dict[str, Any]:

    return {"fill_verification": "verified", "reference_price": price,
            "fill_timestamp": "2026-09-21T09:32:51.956000+00:00",
            "reference_timestamp": "2026-09-21T09:32:51.950000+00:00",
            "reference_source": "binance_spot_agg_trades"}


def make_config(**overrides: Any) -> SimpleNamespace:

    values = dict(PRODUCTION_DEFAULTS)
    values.update(overrides)
    values.setdefault(
        "BOT_INTENT_JOURNAL_PATH",
        str(Path(tempfile.mkdtemp(prefix="llm_trader_test_intents_")) / "bot_position_intents.jsonl"),
    )
    timeframe = values["TIMEFRAME"]
    values.setdefault("TIMEFRAME_MINUTES", TimeframeValidator.to_minutes(timeframe))
    values.setdefault("STOP_LOSS_CHECK_INTERVAL", timeframe)
    values.setdefault("TAKE_PROFIT_CHECK_INTERVAL", timeframe)
    values["QUOTE_CURRENCY"] = overrides.get("QUOTE_CURRENCY", values["CRYPTO_PAIR"].split("/")[1])
    return SimpleNamespace(**values)


class HashingEmbedder:
    DIMENSIONS = 32

    def encode(self, text: str) -> np.ndarray:

        vector = np.zeros(self.DIMENSIONS, dtype=np.float32)
        for token in re.findall(r"[a-z0-9]+", str(text).lower()):
            vector[zlib.crc32(token.encode("utf-8")) % self.DIMENSIONS] += 1.0
        norm = float(np.linalg.norm(vector))
        return vector / norm if norm else vector


def null_logger() -> MagicMock:

    return MagicMock()


def mock_brain() -> MagicMock:

    brain = MagicMock()
    brain.get_context = AsyncMock(return_value="")
    brain.get_vector_context = AsyncMock(return_value="")
    brain.update_from_closed_trade = MagicMock()
    brain.track_position_update = MagicMock()
    brain.record_closed_trade = AsyncMock()
    return brain


def mock_statistics() -> MagicMock:

    stats = MagicMock()
    stats.get_statistics = MagicMock(return_value={})
    stats.recalculate = MagicMock()
    return stats


def mock_persistence() -> MagicMock:

    persistence = MagicMock()
    persistence.data_dir = tempfile.mkdtemp(prefix="llm_trader_test_data_")
    persistence.async_save_trade_decision = AsyncMock()
    persistence.async_save_position = AsyncMock()
    persistence.save_position = MagicMock()
    persistence.load_position = MagicMock(return_value=None)
    persistence.load_pending_exit_report = MagicMock(return_value=None)
    return persistence


def mock_extractor() -> MagicMock:

    extractor = MagicMock()
    extractor.extract_trading_info = MagicMock(return_value=("HOLD", "MEDIUM", None, None, None, ""))
    return extractor


def make_market_conditions(**overrides: Any):

    from src.trading.data_models import MarketConditions

    values: dict[str, Any] = {
        "trend_direction": "NEUTRAL",
        "adx": 20.0,
        "rsi": 50.0,
        "rsi_level": "NEUTRAL",
        "volatility": "MEDIUM",
        "atr": 500.0,
        "atr_percentage": 1.0,
        "macd_signal": "NEUTRAL",
        "bb_position": "MIDDLE",
        "volume_state": "NORMAL",
        "market_sentiment": "NEUTRAL",
        "order_book_bias": "BALANCED",
        "choppiness": 50.0,
    }
    values.update(overrides)
    return MarketConditions(**values)


def make_position(**overrides: Any):

    from src.trading.data_models import Position

    values: dict[str, Any] = {
        "symbol": "BTC/USDT",
        "direction": "LONG",
        "confidence": "HIGH",
        "entry_price": 50000.0,
        "stop_loss": 49000.0,
        "take_profit": 52000.0,
        "size": 0.01,
        "entry_time": datetime(2026, 9, 17, tzinfo=timezone.utc),
        "conditions_at_entry": make_market_conditions(),
    }
    values.update(overrides)
    return Position(**values)


@pytest.fixture
def config() -> SimpleNamespace:
    return make_config()


@pytest.fixture
def logger_double() -> MagicMock:
    return null_logger()


@pytest.fixture
def format_utils():
    from src.utils.format_utils import FormatUtils

    return FormatUtils()


@pytest.fixture
def brain_double() -> MagicMock:
    return mock_brain()


@pytest.fixture
def statistics_double() -> MagicMock:
    return mock_statistics()


@pytest.fixture
def persistence_double() -> MagicMock:
    return mock_persistence()


@pytest.fixture
def extractor_double() -> MagicMock:
    return mock_extractor()


@pytest.fixture
def position():
    return make_position()


@pytest.fixture
def market_conditions():
    return make_market_conditions()


@pytest.fixture
def sqlite_history(tmp_path):
    from src.managers.sqlite_trade_history import SQLiteTradeHistory

    return SQLiteTradeHistory(logger=null_logger(), db_path=str(tmp_path / "trade_history.db"))
