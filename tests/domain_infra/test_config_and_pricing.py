

import io
import json
import math
import os
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

from src.config import loader
from src.config.loader import Config
from src.config.markets import MarketSpec
from src.trading.data_models import MarketConditions, Position, TradeDecision
from src.trading.statistics_calculator import StatisticsCalculator, TradingStatistics
from src.utils.data_utils import (
    SerializableMixin,
    get_last_n_valid,
    get_last_valid_value,
    serialize_for_json,
)
from src.utils.peak_rates import PeakRates
from src.utils.token_counter import ModelPricing, TokenCounter

REQUIRED_GENERAL = (
    "[general]\ncrypto_pairs = BTC/USDC\ntimeframes = 4h\ncandle_limit = 999\n"
    "ai_chart_candle_limit = 125\nmarket_type = spot\n"
)


@dataclass
class TupleModel(SerializableMixin):
    pairs: tuple[tuple[str, float], ...]


@dataclass
class DatetimeModel(SerializableMixin):
    ts: datetime = None  # type: ignore[assignment]
    name: str = ""


def config_with(config_data: dict[str, dict[str, Any]]) -> Config:

    config = object.__new__(Config)
    config._config_data = config_data
    config._env_vars = {}
    config._markets = (MarketSpec("BTC/USDC", "4h", "auto", "default"),)
    if "model_config" in config_data:
        config._build_model_configs()
    return config


@pytest.mark.parametrize(
    ("provider", "key"),
    [
        ("deepseek", "DEEPSEEK_API_KEY"),
        ("opencode", "OPENCODE_API_KEY"),
        ("commandcode", "COMMANDCODE_API_KEY"),
        ("meta", "META_AI_API_KEY"),
        ("openrouter", "OPENROUTER_API_KEY"),
        ("googleai", "GOOGLE_STUDIO_API_KEY"),
    ],
)
@pytest.mark.parametrize("source", ["file", "system"])
def test_only_selected_provider_key_is_needed(tmp_path, monkeypatch, provider, key, source):
    ini = tmp_path / "config.ini"
    ini.write_text(
        REQUIRED_GENERAL
        + f"[ai_providers]\nprovider = {provider}\n"
        "[model_config]\nmax_tokens = 1024\ngoogle_max_tokens = 1024\n",
        encoding="utf-8",
    )
    env_path = tmp_path / "keys.env"
    credentials = {key: "selected-provider-test-key"} if key else {}
    if source == "file":
        env_path.write_text(
            "\n".join(f"{name}={value}" for name, value in credentials.items()),
            encoding="utf-8",
        )
    monkeypatch.setattr(loader, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(loader, "CONFIG_FILES", ("config.ini",))
    monkeypatch.setattr(loader, "KEYS_ENV_PATH", env_path)
    with patch.dict(os.environ, credentials if source == "system" else {}, clear=True):
        config = Config()
    for name in ("DEEPSEEK_API_KEY", "OPENCODE_API_KEY", "COMMANDCODE_API_KEY", "META_AI_API_KEY", "OPENROUTER_API_KEY", "GOOGLE_STUDIO_API_KEY"):
        assert config.get_env(name) == credentials.get(name)


@pytest.mark.parametrize("key", ["brain_max_tokens", "request_max_tokens"])
@pytest.mark.parametrize("value", [0, -1, True, 1.5, "bad"])
def test_prompt_budget_rejects_invalid_integer_settings(key, value):
    config = config_with({"prompt_budget": {key: value}})
    with pytest.raises(ValueError, match="positive integer"):
        config._validate_prompt_budget()


def test_prompt_budget_defaults_and_exact_model_keys(tmp_path, monkeypatch):
    ini = tmp_path / "config.ini"
    ini.write_text(
        REQUIRED_GENERAL
        + "[ai_providers]\nprovider = custom\ncustom_base_url = http://localhost:1234/v1\n[model_config]\nmax_tokens = 1024\n"
        "[model_context_windows]\ncustom/MyCaseModel = 32768\n"
        "[prompt_budget]\nbrain_max_tokens = 60000\nrequest_max_tokens = 120000\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(loader, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(loader, "CONFIG_FILES", ("config.ini",))
    monkeypatch.setattr(loader, "KEYS_ENV_PATH", tmp_path / "missing.env")
    with patch.dict(os.environ, {}, clear=True):
        config = Config()
    assert config.BRAIN_MAX_TOKENS == 60000
    assert config.PROMPT_MAX_TOKENS == 120000
    assert config.MODEL_CONTEXT_WINDOWS["custom/MyCaseModel"] == 32768
    assert "custom/mycasemodel" not in config.MODEL_CONTEXT_WINDOWS
    assert config.MODEL_CONTEXT_WINDOWS["deepseek/deepseek-flash"] == 1000000


@pytest.mark.parametrize("key,value", [("invalid/model", 1000), ("deepseek/", 1000), ("custom/model", False), ("custom/model", -1), ("local/model", 1000)])
def test_prompt_budget_rejects_invalid_model_context_entries(key, value):
    config = config_with({"model_context_windows": {key: value}})
    with pytest.raises(ValueError):
        config._validate_prompt_budget()


def test_model_key_case_support_does_not_allow_duplicate_standard_options(tmp_path, monkeypatch):
    ini = tmp_path / "config.ini"
    ini.write_text("[ai_providers]\nprovider = custom\nPROVIDER = deepseek\n", encoding="utf-8")
    monkeypatch.setattr(loader, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(loader, "CONFIG_FILES", ("config.ini",))
    monkeypatch.setattr(loader, "KEYS_ENV_PATH", tmp_path / "missing.env")
    with patch.dict(os.environ, {}, clear=True), pytest.raises(RuntimeError, match="Duplicate option provider"):
        Config()


def test_system_credentials_override_file_without_mutating_environment(tmp_path, monkeypatch):
    env_path = tmp_path / "keys.env"
    env_path.write_text(
        "DEEPSEEK_API_KEY=file-key\nOPENROUTER_API_KEY=file-or-key\n"
        "MAIN_CHANNEL_ID=123456789\nADMIN_USER_IDS=1, 2\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(loader, "KEYS_ENV_PATH", env_path)
    config = Config.__new__(Config)
    config._env_vars = {}
    environment = {
        "DEEPSEEK_API_KEY": "0123456789",
        "OPENROUTER_API_KEY": "",
        "MAIN_CHANNEL_ID": "987654321",
        "ADMIN_USER_IDS": "3, 4",
    }
    with patch.dict(os.environ, environment, clear=True):
        config._load_environment()
        assert dict(os.environ) == environment
    assert config.DEEPSEEK_API_KEY == "0123456789"
    assert config.OPENROUTER_API_KEY == ""
    assert config.MAIN_CHANNEL_ID == 987654321
    assert config.get_env("ADMIN_USER_IDS") == [3, 4]


def test_missing_selected_provider_key_still_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(loader, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(loader, "CONFIG_FILES", ("config.ini",))
    monkeypatch.setattr(loader, "KEYS_ENV_PATH", tmp_path / "absent.env")
    for provider, key in (
        ("deepseek", "DEEPSEEK_API_KEY"),
        ("opencode", "OPENCODE_API_KEY"),
        ("commandcode", "COMMANDCODE_API_KEY"),
    ):
        ini = tmp_path / "config.ini"
        ini.write_text(
            REQUIRED_GENERAL + f"[ai_providers]\nprovider = {provider}\n[model_config]\nmax_tokens = 1024\n",
            encoding="utf-8",
        )
        with patch.dict(os.environ, {}, clear=True), pytest.raises(RuntimeError, match=key):
            Config()


def test_opencode_model_config_uses_only_its_own_keys():
    config = config_with(
        {
            "ai_providers": {"provider": "custom", "custom_base_url": "http://localhost:1234/v1", "opencode_model": "deepseek-v4.1-flash"},
            "model_config": {
                "max_tokens": 256,
                "opencode_max_tokens": 128,
                "opencode_reasoning_effort": "high",
            },
        }
    )

    assert config.get_model_config("deepseek-v4.1-flash") == {"max_tokens": 128, "reasoning_effort": "high"}

    silent = config_with(
        {
            "ai_providers": {"provider": "custom", "custom_base_url": "http://localhost:1234/v1", "opencode_model": "glm-5.3-flash"},
            "model_config": {"max_tokens": 256},
        }
    )
    assert silent.get_model_config("glm-5.3-flash") == {"max_tokens": 256}


def test_commandcode_model_config_uses_only_its_own_keys():
    config = config_with(
        {
            "ai_providers": {"provider": "custom", "custom_base_url": "http://localhost:1234/v1", "commandcode_model": "deepseek/deepseek-v4.1-flash"},
            "model_config": {
                "max_tokens": 256,
                "commandcode_max_tokens": 128,
                "commandcode_reasoning_effort": "high",
            },
        }
    )

    assert config.get_model_config("deepseek/deepseek-v4.1-flash") == {
        "max_tokens": 128,
        "reasoning_effort": "high",
    }

    silent = config_with(
        {
            "ai_providers": {"provider": "custom", "custom_base_url": "http://localhost:1234/v1", "commandcode_model": "deepseek/deepseek-v4.1-flash-fast"},
            "model_config": {"max_tokens": 256},
        }
    )
    assert silent.get_model_config("deepseek/deepseek-v4.1-flash-fast") == {"max_tokens": 256}


def test_provider_sampling_keys_are_sent_only_when_set():
    config = config_with(
        {
            "ai_providers": {
                "provider": "custom",
                "custom_base_url": "http://localhost:1234/v1",
                "opencode_model": "deepseek-v4.1-flash",
            },
            "model_config": {
                "max_tokens": 256,
                "opencode_max_tokens": 128,
                "opencode_reasoning_effort": "high",
                "opencode_temperature": 0.3,
                "opencode_top_p": 0.8,
                "opencode_top_k": 20,
            },
        }
    )

    assert config.get_model_config("deepseek-v4.1-flash") == {
        "max_tokens": 128,
        "reasoning_effort": "high",
        "temperature": 0.3,
        "top_p": 0.8,
        "top_k": 20,
    }

    blank = config_with(
        {
            "ai_providers": {
                "provider": "custom",
                "custom_base_url": "http://localhost:1234/v1",
                "opencode_model": "deepseek-v4.1-flash",
            },
            "model_config": {
                "max_tokens": 256,
                "opencode_max_tokens": 128,
                "opencode_temperature": "",
                "opencode_top_p": "",
                "opencode_top_k": "",
            },
        }
    )
    assert blank.get_model_config("deepseek-v4.1-flash") == {"max_tokens": 128}

    written_as_one = config_with(
        {
            "ai_providers": {
                "provider": "custom",
                "custom_base_url": "http://localhost:1234/v1",
                "opencode_model": "deepseek-v4.1-flash",
            },
            "model_config": {"max_tokens": 256, "opencode_temperature": True},
        }
    )
    assert written_as_one.get_model_config("deepseek-v4.1-flash")["temperature"] == 1.0


def test_convert_value_coercion_matrix():
    convert = Config._convert_value

    assert convert("") == ""
    assert convert("42") == 42 and type(convert("42")) is int
    assert convert("075") == 75 and type(convert("075")) is int
    assert convert("-1") == -1.0 and type(convert("-1")) is float
    assert convert("3.14") == 3.14
    assert convert("1e5") == 100000.0
    assert convert("2.5e-3") == 0.0025
    for raw in ("true", "True", "TRUE", "yes", "on", "1"):
        assert convert(raw) is True, raw
    for raw in ("false", "False", "FALSE", "no", "off", "0"):
        assert convert(raw) is False, raw
    assert convert("a, b, c") == ["a", "b", "c"]
    assert convert("1.0,2.0") == ["1.0", "2.0"]
    assert convert("some-value") == "some-value"
    assert convert("4h") == "4h"
    assert math.isnan(convert("NaN"))
    assert math.isinf(convert("inf")) and convert("inf") > 0
    assert math.isinf(convert("-inf")) and convert("-inf") < 0


def test_get_config_falls_back_on_missing_section_or_key():
    config = Config.__new__(Config)
    config._config_data = {}

    assert config.get_config("nonexistent", "key", "fallback") == "fallback"

    config._config_data["existing"] = {}
    assert config.get_config("existing", "missing_key", 42) == 42

    config._config_data["test"] = {"key": "real_value"}
    assert config.get_config("test", "key") == "real_value"


def test_ini_loading_strips_inline_comments_and_keeps_percent_values(tmp_path, monkeypatch):
    config_path = tmp_path / "config.ini"
    config_path.write_text(
        """
[rag]
update_interval_hours = 4               # hours between RAG rebuilds
news_sources = coindesk, cointelegraph  # enabled feeds

[demo_trading]
transaction_fee_percent = 0.00075       # 0.075% maker fee

[risk_management]
sl_tightening_scalping = 0.25           # < 1h timeframe

[debug]
note = keep 20% buffer                  # literal percent in value is valid
""".strip(),
        encoding="utf-8",
    )
    monkeypatch.setattr(loader, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(loader, "CONFIG_FILES", ("config.ini",))
    config = Config.__new__(Config)
    config._config_data = {}
    config._config_paths = [config_path]

    config._load_ini_config()

    assert config._config_data["rag"]["update_interval_hours"] == 4
    assert config._config_data["rag"]["news_sources"] == ["coindesk", "cointelegraph"]
    assert config._config_data["demo_trading"]["transaction_fee_percent"] == 0.00075
    assert config._config_data["risk_management"]["sl_tightening_scalping"] == 0.25
    assert config._config_data["debug"]["note"] == "keep 20% buffer"


def test_shipped_example_config_loads_without_comment_text(monkeypatch):
    config = Config.__new__(Config)
    config._config_data = {}
    config._config_paths = [
        loader.CONFIG_DIR / (name + ".example") for name in loader.CONFIG_FILES
    ]

    config._load_ini_config()

    assert config._config_data["rag"]["update_interval_hours"] == 4
    assert config._config_data["rag"]["news_max_concurrency"] == 6
    assert config._config_data["rag"]["news_source_weights"] == {
        "coindesk": 1.0,
        "cointelegraph": 1.0,
        "decrypt": 0.9,
        "cryptoslate": 0.8,
    }
    assert config._config_data["risk_management"]["sl_tightening_scalping"] == 0.25
    assert config._config_data["cooldowns"]["file_message_expiry"] == 168
    assert config._config_data["exchanges"]["supported"] == [
        "binance",
        "kucoin",
        "mexc",
        "hyperliquid",
    ]


def test_source_weights_parse_one_pair_many_pairs_and_reject_a_malformed_entry():
    assert Config._parse_source_weights("coindesk:1.0") == {"coindesk": 1.0}
    assert Config._parse_source_weights("CoinDesk:1.0, decrypt:0.9") == {
        "coindesk": 1.0,
        "decrypt": 0.9,
    }
    with pytest.raises(ValueError, match="name:weight"):
        Config._parse_source_weights("coindesk:1.0,bad")


def test_executor_max_position_usdc_coercion():
    def build(max_value):
        return config_with({"executor_api": {"max_position_usdc": max_value}})

    parsed = build("100.0").EXECUTOR_MAX_POSITION_USDC
    assert parsed == 100.0 and type(parsed) is float
    assert build("not-a-number").EXECUTOR_MAX_POSITION_USDC == 0.0
    assert config_with({}).EXECUTOR_MAX_POSITION_USDC == 0.0


def test_the_display_zone_is_a_validated_config_key():
    assert config_with({"general": {"timezone": " Europe/Warsaw "}}).TIMEZONE == "Europe/Warsaw"
    assert config_with({}).TIMEZONE == ""

    broken = config_with({"general": {"timezone": "Europe/Warsow"}})
    with pytest.raises(ValueError, match=r"\[general\] timezone"):
        broken._validate_timezone()


def test_the_intent_journal_follows_the_data_directory():
    configured = config_with(
        {"directories": {"data_dir": "custom_data"}, "executor_api": {"intent_journal_path": "j/intents.jsonl"}}
    )
    assert configured.BOT_INTENT_JOURNAL_PATH == "j/intents.jsonl"

    default = config_with({"directories": {"data_dir": "custom_data"}})
    assert default.BOT_INTENT_JOURNAL_PATH == os.path.join("custom_data", "trading", "bot_position_intents.jsonl")


def test_model_pricing_uses_configured_rates():
    pricing = ModelPricing()

    assert pricing.get_cost("google", "gemini-3.5-flash", input_tokens=1_000_000, output_tokens=1_000_000) == 10.50


def test_commandcode_pricing_doubles_in_the_peak_window():
    pricing = ModelPricing()

    off_peak = pricing.get_cost(
        "commandcode", "deepseek/deepseek-v4.1-flash",
        input_tokens=1_000_000, output_tokens=1_000_000, at=WEDNESDAY_LATE,
    )
    peak = pricing.get_cost(
        "commandcode", "deepseek/deepseek-v4.1-flash",
        input_tokens=1_000_000, output_tokens=1_000_000, at=WEDNESDAY_PEAK,
    )

    assert off_peak == 0.75
    assert peak == 1.50
    assert pricing.cost_note("commandcode", "deepseek/deepseek-v4.1-flash", WEDNESDAY_PEAK) == "peak x2 @ 02:00 UTC"


def test_model_pricing_degrades_to_empty_tables_on_missing_or_corrupt_file():
    with patch("builtins.open", side_effect=FileNotFoundError):
        missing = ModelPricing()

    assert missing._pricing == {"google": {}, "openrouter": {}}
    assert missing.get_cost("google", "gemini-3.5-flash", input_tokens=1000, output_tokens=1000) is None

    with patch("builtins.open", return_value=io.StringIO("{not-json")):
        corrupt = ModelPricing()

    assert corrupt._pricing == {"google": {}, "openrouter": {}}
    assert corrupt.get_cost("openrouter", "any-model", input_tokens=1000, output_tokens=1000) is None


def test_model_config_mapping_penalty_aliases_and_google_runtime_keys():
    canonical = config_with(
        {
            "ai_providers": {"provider": "openrouter"},
            "model_config": {
                "max_tokens": 256,
                "temperature": 0.7,
                "top_p": 0.9,
                "top_k": 40,
                "frequency_penalty": 0.3,
                "freq_penalty": 0.1,
                "presence_penalty": 0.4,
                "pres_penalty": 0.2,
            },
        }
    ).get_model_config("openrouter/model")
    assert canonical["frequency_penalty"] == 0.3
    assert canonical["presence_penalty"] == 0.4
    assert "freq_penalty" not in canonical
    assert "pres_penalty" not in canonical
    assert canonical["max_tokens"] == 256

    legacy = config_with(
        {"ai_providers": {"provider": "openrouter"}, "model_config": {"max_tokens": 256, "freq_penalty": 0.1, "pres_penalty": 0.2}}
    )
    legacy_config = legacy.get_model_config("openrouter/model")
    assert legacy_config["frequency_penalty"] == 0.1
    assert legacy_config["presence_penalty"] == 0.2

    google = config_with(
        {
            "ai_providers": {"provider": "googleai", "google_studio_model": "gemini-3.5-flash"},
            "model_config": {
                "max_tokens": 256,
                "google_max_tokens": 128,
                "google_thinking_level": "medium",
                    },
        }
    ).get_model_config("gemini-3.5-flash")
    assert google["max_tokens"] == 128
    assert google["thinking_level"] == "medium"
    assert "temperature" not in google
    assert "top_p" not in google
    assert "top_k" not in google


def test_serialize_for_json_handles_primitives_numpy_and_non_finite_values():
    data = {
        "str": "hello",
        "int": 10,
        "bool": True,
        "none": None,
        "float": 3.14,
        "nan": float("nan"),
        "inf": float("inf"),
        "np_int": np.int64(42),
        "np_float": np.float64(3.14),
        "np_nan": np.float64(np.nan),
        "array": np.array([1.0, 2.0]),
    }

    serialized = serialize_for_json(data)

    assert serialized["str"] == "hello"
    assert serialized["int"] == 10
    assert serialized["bool"] is True
    assert serialized["none"] is None
    assert serialized["float"] == 3.14
    assert serialized["nan"] is None
    assert serialized["inf"] is None
    assert serialized["np_int"] == 42
    assert serialized["np_float"] == 3.14
    assert serialized["np_nan"] is None
    assert serialized["array"] == [1.0, 2.0]


def test_last_valid_value_helpers_skip_nan_and_empty_arrays():
    assert get_last_valid_value(np.array([1.0, np.nan, 3.5, np.nan])) == 3.5
    assert get_last_valid_value(np.array([np.nan, np.nan]), default=0.0) == 0.0
    assert get_last_valid_value(np.array([]), default=-1.0) == -1.0
    assert get_last_valid_value(np.array([np.inf, 2.0])) == 2.0

    np.testing.assert_array_equal(get_last_n_valid(np.array([1.0, 2.0, np.nan, 4.0, 5.0, np.nan]), 3), [2.0, 4.0, 5.0])
    assert len(get_last_n_valid(np.array([]), 5)) == 0
    assert get_last_n_valid(np.array([np.nan, 7.0]), 1).tolist() == [7.0]


def test_serializable_mixin_restores_tuples_and_rejects_corrupt_datetime():
    model = TupleModel.from_dict({"pairs": [["trend", 80.0], ["volume", 55.5]]})

    assert model.pairs == (("trend", 80.0), ("volume", 55.5))
    assert type(model.pairs) is tuple
    assert type(model.pairs[0]) is tuple

    with pytest.raises(ValueError, match="Cannot convert"):
        DatetimeModel.from_dict({"ts": "not-a-date", "name": "test"})


def test_statistics_calculator_trade_pairing_and_pnl():
    calculator = StatisticsCalculator()

    def history(*rows):
        return [{"action": action, "price": price, "quantity": quantity} for action, price, quantity in rows]

    assert calculator.calculate_from_history(history(("BUY", 100.0, 1.0), ("CLOSE", 110.0, 1.0))).total_pnl_quote == 10.0

    short = calculator.calculate_from_history(history(("SELL", 110.0, 1.0), ("CLOSE_SHORT", 100.0, 1.0)))
    assert (short.total_trades, short.winning_trades, short.total_pnl_quote) == (1, 1, 10.0)

    assert calculator.calculate_from_history(history(("CLOSE", 110.0, 1.0), ("BUY", 100.0, 1.0), ("CLOSE", 105.0, 1.0))).total_trades == 1
    assert calculator.calculate_from_history(history(("BUY", 100.0, 1.0), ("CLOSE", 110.0, 1.0), ("CLOSE", 115.0, 1.0))).total_trades == 1
    warnings = []
    ambiguous = history(("CLOSE", 90.0, 1.0), ("BUY", 100.0, 1.0), ("BUY", 120.0, 1.0), ("CLOSE", 110.0, 1.0))
    for row_id, row in enumerate(ambiguous, start=1):
        row["id"] = row_id
    stats = calculator.calculate_from_history(ambiguous, warn=warnings.append)
    assert (stats.total_trades, stats.total_pnl_quote) == (1, -10.0)
    assert warnings == [
        "Trade statistics: ignored close 1 without an entry",
        "Trade statistics: entry 3 replaced unmatched entry 2",
    ]
    assert calculator.calculate_from_history(history(("BUY", 0.0, 1.0), ("CLOSE", 110.0, 1.0))).total_trades == 0


def test_statistics_calculator_long_signal_direction_and_bad_exit_price():
    rows = [
        {"id": 1, "action": "LONG", "price": 100.0, "quantity": 1.0},
        {"id": 2, "action": "CLOSE_LONG", "price": 110.0, "quantity": 1.0},
        {"id": 3, "action": "BUY", "price": 100.0, "quantity": 1.0},
        {"id": 4, "action": "CLOSE", "price": None, "quantity": 1.0},
        {"id": 5, "action": "BUY", "price": 100.0, "quantity": 1.0},
        {"id": 6, "action": "CLOSE", "price": float("nan"), "quantity": 1.0},
    ]
    warnings = []
    scan = StatisticsCalculator.scan_closed_trades(rows, warnings.append)

    assert [trade.direction for trade in scan.trades] == ["LONG"]
    assert scan.excluded_trades == 2
    assert len(warnings) == 2


def test_statistics_calculator_without_closed_trades_keeps_initial_capital():
    for history in ([], [{"action": "BUY", "price": 100.0, "quantity": 1.0}]):
        stats = StatisticsCalculator.calculate_from_history(history, initial_capital=2500.0)
        assert (stats.initial_capital, stats.current_capital) == (2500.0, 2500.0)


def test_statistics_calculator_degenerate_metrics():
    calculator = StatisticsCalculator()

    def history(*rows):
        return [{"action": action, "price": price, "quantity": quantity} for action, price, quantity in rows]

    empty = calculator.calculate_from_history([])
    assert (empty.total_trades, empty.win_rate) == (0, 0.0)

    single_win = calculator.calculate_from_history(history(("BUY", 100.0, 1.0), ("CLOSE", 110.0, 1.0)))
    assert math.isinf(single_win.profit_factor)
    assert single_win.sharpe_ratio == 0.0
    assert single_win.sortino_ratio == 0.0

    all_wins = calculator.calculate_from_history(
        history(("BUY", 100.0, 1.0), ("CLOSE", 110.0, 1.0), ("BUY", 100.0, 1.0), ("CLOSE", 105.0, 1.0))
    )
    assert math.isinf(all_wins.sortino_ratio) and all_wins.sortino_ratio > 0

    single_loss = calculator.calculate_from_history(history(("BUY", 100.0, 1.0), ("CLOSE", 90.0, 1.0)))
    assert single_loss.max_drawdown_pct < 0
    assert single_loss.worst_trade_pct < 0

    zero_capital = calculator.calculate_from_history(history(("BUY", 100.0, 1.0), ("CLOSE", 110.0, 1.0)), initial_capital=0.0)
    assert zero_capital.total_pnl_pct == 0.0


def test_statistics_and_models_survive_json_round_trip_with_non_finite_values():
    stats = TradingStatistics(total_trades=5, winning_trades=5, sortino_ratio=float("inf"), profit_factor=float("inf"))
    loaded_raw = json.loads(json.dumps(serialize_for_json(stats.to_dict())))
    assert loaded_raw["sortino_ratio"] is None
    assert loaded_raw["profit_factor"] is None
    restored = TradingStatistics.from_dict(loaded_raw)
    assert (restored.sortino_ratio, restored.profit_factor) == (0.0, 0.0)

    nan_stats = TradingStatistics(win_rate=float("nan"), sharpe_ratio=float("nan"))
    restored_nan = TradingStatistics.from_dict(json.loads(json.dumps(serialize_for_json(nan_stats.to_dict()))))
    assert (restored_nan.win_rate, restored_nan.sharpe_ratio) == (0.0, 0.0)

    corrupted = TradingStatistics.from_dict(
        {field: None for field in ("total_trades", "winning_trades", "losing_trades", "win_rate", "total_pnl_pct",
                                   "total_pnl_quote", "initial_capital", "current_capital", "avg_trade_pct",
                                   "best_trade_pct", "worst_trade_pct", "max_drawdown_pct", "avg_drawdown_pct",
                                   "sharpe_ratio", "sortino_ratio", "profit_factor")}
    )
    assert (corrupted.total_trades, corrupted.win_rate, corrupted.initial_capital) == (0, 0.0, 0.0)


def test_position_and_trade_decision_round_trip_through_json():
    position = Position(
        symbol="BTC/USDC",
        direction="LONG",
        confidence="HIGH",
        entry_price=50000.0,
        stop_loss=49000.0,
        take_profit=52000.0,
        size=0.001,
        entry_time=datetime(2026, 5, 25, 12, 0, 0, tzinfo=timezone.utc),
        entry_fee=3.75,
        size_pct=0.05,
        tp_distance_pct=4.0,
        sl_distance_pct=2.0,
        confluence_factors=(("trend", 0.8), ("momentum", 0.6)),
        conditions_at_entry=MarketConditions(),
    )

    restored = Position.from_dict(json.loads(json.dumps(serialize_for_json(position.to_dict()))))

    assert restored.symbol == "BTC/USDC"
    assert restored.direction == "LONG"
    assert restored.entry_price == 50000.0
    assert restored.stop_loss == 49000.0
    assert restored.size_pct == 0.05
    assert type(restored.entry_time) is datetime
    assert restored.confluence_factors == (("trend", 0.8), ("momentum", 0.6))
    assert all(type(factor) is tuple for factor in restored.confluence_factors)

    decision = TradeDecision(
        timestamp=datetime(2026, 5, 25, 12, 0, 0, tzinfo=timezone.utc),
        symbol="BTC/USDC",
        action="HOLD",
        confidence="MEDIUM",
        price=50000.0,
        stop_loss=None,
        take_profit=None,
        position_size=0.0,
        reasoning="Test reasoning",
    )
    restored_decision = TradeDecision.from_dict(json.loads(json.dumps(serialize_for_json(decision.to_dict()))))

    assert restored_decision.stop_loss is None
    assert restored_decision.take_profit is None
    assert restored_decision.action == "HOLD"


def test_position_from_dict_restores_confluence_tuples_from_plain_lists():
    position = Position.from_dict(
        {
            "symbol": "BTC/USDC",
            "direction": "LONG",
            "confidence": "HIGH",
            "entry_price": 50000.0,
            "stop_loss": 49000.0,
            "take_profit": 52000.0,
            "size": 0.001,
            "entry_time": "2026-05-25T12:00:00+00:00",
            "confluence_factors": [["trend", 0.8], ["momentum", 0.6]],
            "conditions_at_entry": MarketConditions().to_dict(),
        }
    )

    assert type(position.confluence_factors) is tuple
    assert position.confluence_factors == (("trend", 0.8), ("momentum", 0.6))
    assert all(type(factor) is tuple for factor in position.confluence_factors)


WEDNESDAY_PEAK = datetime(2026, 9, 23, 2, 0, tzinfo=timezone.utc)
WEDNESDAY_OFF_PEAK = datetime(2026, 9, 23, 5, 0, tzinfo=timezone.utc)
WEDNESDAY_LATE = datetime(2026, 9, 23, 12, 0, tzinfo=timezone.utc)
SATURDAY_NIGHT = datetime(2026, 9, 26, 2, 0, tzinfo=timezone.utc)
BILLING_WINDOW_MODEL = ("opencode", "deepseek-v4.1-flash")
PRICING_FILE = Path(__file__).resolve().parents[2] / "config" / "model_pricing.json"


def test_peak_rates_use_builtin_defaults_when_no_file_exists(tmp_path):
    rates = PeakRates(str(tmp_path / "missing.json"))

    assert rates.multiplier("deepseek", "deepseek-flash", WEDNESDAY_PEAK) == 1.0
    assert rates.multiplier("deepseek", "deepseek-flash", WEDNESDAY_OFF_PEAK) == 0.5
    assert rates.multiplier("deepseek", "deepseek-flash", WEDNESDAY_LATE) == 0.5
    assert rates.multiplier("deepseek", "deepseek-v4-pro", SATURDAY_NIGHT) == 0.5
    assert rates.tier_label("deepseek", "deepseek-flash", WEDNESDAY_PEAK) == "peak x1 @ 02:00 UTC"
    assert rates.tier_label("deepseek", "deepseek-flash", SATURDAY_NIGHT) == "off-peak x0.5 @ 02:00 UTC"


def test_peak_rates_leave_unlisted_providers_and_models_flat(tmp_path):
    rates = PeakRates(str(tmp_path / "missing.json"))

    assert rates.multiplier("google", "gemini-3.8-flash", WEDNESDAY_PEAK) == 1.0
    assert rates.tier_label("google", "gemini-3.8-flash", WEDNESDAY_PEAK) is None
    assert rates.multiplier("deepseek", "a-model-nobody-configured", WEDNESDAY_PEAK) == 1.0
    assert rates.resolve("deepseek", "a-model-nobody-configured")["peak_windows_utc"] == []


def test_peak_rates_file_merges_over_the_builtin_entry(tmp_path):
    path = tmp_path / "peak_rates.json"
    path.write_text(
        json.dumps(
            {
                "deepseek": {
                    "off_peak_multiplier": 0.25,
                    "peak_windows_utc": [{"days": ["mon-fri"], "start_utc": "01:00", "end_utc": "04:00"}],
                }
            }
        ),
        encoding="utf-8",
    )

    rates = PeakRates(str(path))

    assert rates.multiplier("deepseek", "deepseek-flash", WEDNESDAY_PEAK) == 1.0
    assert rates.multiplier("deepseek", "deepseek-flash", WEDNESDAY_OFF_PEAK) == 0.25
    assert rates.multiplier("deepseek", "deepseek-flash", SATURDAY_NIGHT) == 0.25
    assert rates.tier_label("deepseek", "deepseek-flash", WEDNESDAY_OFF_PEAK) == "off-peak x0.25 @ 05:00 UTC"
    assert rates.multiplier("deepseek", "a-model-nobody-configured", WEDNESDAY_PEAK) == 1.0


def test_peak_rates_default_entry_covers_unlisted_providers(tmp_path):
    path = tmp_path / "peak_rates.json"
    path.write_text(
        json.dumps(
            {
                "_default": {
                    "peak_multiplier": 3.0,
                    "off_peak_multiplier": 1.5,
                    "peak_windows_utc": [{"days": ["sat", "sun"], "start_utc": "00:00", "end_utc": "23:59"}],
                }
            }
        ),
        encoding="utf-8",
    )

    rates = PeakRates(str(path))

    assert rates.multiplier("openrouter", "any-model", SATURDAY_NIGHT) == 3.0
    assert rates.multiplier("openrouter", "any-model", WEDNESDAY_LATE) == 1.5


def test_peak_rates_fall_back_to_defaults_on_a_malformed_file(tmp_path):
    path = tmp_path / "peak_rates.json"
    path.write_text("{not-json", encoding="utf-8")

    rates = PeakRates(str(path))

    assert rates.multiplier("deepseek", "deepseek-flash", WEDNESDAY_OFF_PEAK) == 0.5


def test_model_pricing_scales_rates_by_the_active_billing_window(tmp_path):
    pricing = ModelPricing(peak_rates=PeakRates(str(tmp_path / "missing.json")))

    peak = pricing.get_cost("deepseek", "deepseek-flash", 1_000_000, 0, at=WEDNESDAY_PEAK)
    off_peak = pricing.get_cost("deepseek", "deepseek-flash", 1_000_000, 0, at=SATURDAY_NIGHT)

    assert peak == pytest.approx(0.30)
    assert off_peak == pytest.approx(0.15)
    assert pricing.cost_note("deepseek", "deepseek-flash", SATURDAY_NIGHT) == "off-peak x0.5 @ 02:00 UTC"
    assert pricing.cost_note("google", "gemini-3.8-flash", SATURDAY_NIGHT) is None


def test_model_pricing_scales_opencode_rates_by_the_billing_window(tmp_path):
    pricing = ModelPricing(peak_rates=PeakRates(str(tmp_path / "missing.json")))

    peak = pricing.get_cost("opencode", "deepseek-v4.1-flash", 1_000_000, 1_000_000, at=WEDNESDAY_PEAK)
    off_peak = pricing.get_cost("opencode", "deepseek-v4.1-flash", 1_000_000, 1_000_000, at=SATURDAY_NIGHT)

    assert off_peak == pytest.approx(0.75)
    assert peak == pytest.approx(1.50)
    assert pricing.cost_note("opencode", "deepseek-v4.1-flash", WEDNESDAY_PEAK) == "peak x2 @ 02:00 UTC"
    assert pricing.cost_note("opencode", "glm-5.3-flash", WEDNESDAY_PEAK) is None


@pytest.mark.parametrize(
    "moment,multiplier",
    [
        (datetime(2026, 9, 21, 0, 59, tzinfo=timezone.utc), 1.0),
        (datetime(2026, 9, 23, 0, 59, tzinfo=timezone.utc), 1.0),
        (datetime(2026, 9, 23, 1, 0, tzinfo=timezone.utc), 2.0),
        (datetime(2026, 9, 23, 3, 59, tzinfo=timezone.utc), 2.0),
        (datetime(2026, 9, 23, 4, 0, tzinfo=timezone.utc), 1.0),
        (datetime(2026, 9, 23, 5, 59, tzinfo=timezone.utc), 1.0),
        (datetime(2026, 9, 23, 6, 0, tzinfo=timezone.utc), 2.0),
        (datetime(2026, 9, 23, 9, 59, tzinfo=timezone.utc), 2.0),
        (datetime(2026, 9, 23, 10, 0, tzinfo=timezone.utc), 1.0),
        (datetime(2026, 9, 25, 10, 0, tzinfo=timezone.utc), 1.0),
        (datetime(2026, 9, 26, 2, 0, tzinfo=timezone.utc), 1.0),
        (datetime(2026, 9, 27, 23, 59, tzinfo=timezone.utc), 1.0),
    ],
    ids=[
        "monday-before",
        "wednesday-before",
        "first-window-starts",
        "last-minute-of-first-window",
        "first-window-ends",
        "gap",
        "second-window-starts",
        "last-minute-of-second-window",
        "second-window-ends",
        "friday-after",
        "saturday",
        "sunday-night",
    ],
)
def test_peak_windows_are_half_open_utc_intervals(tmp_path, moment, multiplier):
    rates = PeakRates(str(tmp_path / "missing.json"))

    assert rates.multiplier(*BILLING_WINDOW_MODEL, moment) == multiplier


def test_peak_windows_read_the_utc_instant_not_the_local_clock(tmp_path):
    rates = PeakRates(str(tmp_path / "missing.json"))

    summer = datetime(2026, 7, 1, 5, 4, tzinfo=timezone(timedelta(hours=2)))
    winter = datetime(2026, 11, 11, 5, 4, tzinfo=timezone(timedelta(hours=1)))

    assert rates.tier_label(*BILLING_WINDOW_MODEL, summer) == "peak x2 @ 03:04 UTC"
    assert rates.tier_label(*BILLING_WINDOW_MODEL, winter) == "off-peak x1 @ 04:04 UTC"


def test_billing_window_label_carries_the_utc_clock_of_the_request(tmp_path):
    rates = PeakRates(str(tmp_path / "missing.json"))

    label = rates.tier_label(*BILLING_WINDOW_MODEL)
    match = re.fullmatch(r"(peak x2|off-peak x1) @ (\d\d):(\d\d) UTC", label or "")

    assert match
    now = datetime.now(timezone.utc)
    assert abs(int(match.group(2)) * 60 + int(match.group(3)) - (now.hour * 60 + now.minute)) <= 1


def test_every_priced_model_states_a_rate_and_a_source():
    table = json.loads(PRICING_FILE.read_text(encoding="utf-8"))

    priced = {
        (provider, model): entry
        for provider, models in table.items()
        if not provider.startswith("_")
        for model, entry in models.items()
        if not model.startswith("_")
    }

    for (provider, model), entry in priced.items():
        assert entry["input_per_million"] > 0, (provider, model)
        assert entry["output_per_million"] > 0, (provider, model)
        assert len(entry["description"]) > 20, (provider, model)
    assert len(priced) >= 45


@pytest.mark.parametrize(
    "provider,model",
    [
        ("opencode", "deepseek-v4.1-flash"),
        ("opencode", "deepseek-v4-pro"),
        ("opencode", "glm-5.3-flash"),
        ("opencode", "kimi-k3"),
        ("opencode", "qwen3.8-flash"),
        ("opencode", "claude-haiku-5-5"),
        ("opencode", "grok-4.7"),
        ("openrouter", "deepseek/deepseek-v4.1-flash-1017"),
        ("openrouter", "z-ai/glm-5.3-flash"),
        ("openrouter", "anthropic/claude-opus-5.5"),
        ("openrouter", "moonshotai/kimi-k3.1-pro"),
        ("meta", "muse-ember-1.1"),
        ("google", "gemini-4-argon"),
    ],
)
def test_the_models_people_switch_to_have_a_price(tmp_path, provider, model):
    pricing = ModelPricing(peak_rates=PeakRates(str(tmp_path / "missing.json")))

    assert pricing.get_cost(provider, model, 1_000_000, 1_000_000, at=SATURDAY_NIGHT) is not None


def test_meta_pricing_is_flat_across_billing_windows(tmp_path):
    pricing = ModelPricing(peak_rates=PeakRates(str(tmp_path / "missing.json")))

    for moment in (WEDNESDAY_PEAK, WEDNESDAY_OFF_PEAK, SATURDAY_NIGHT):
        assert pricing.get_cost("meta", "muse-ember-1.1", 1_000_000, 1_000_000, at=moment) == pytest.approx(0.42)
        assert pricing.cost_note("meta", "muse-ember-1.1", moment) is None


def test_cost_log_reports_the_billing_window():
    class CapturingLogger:
        def __init__(self):
            self.lines: list[str] = []

        def info(self, message: str, *args: Any) -> None:
            self.lines.append(message % args)

    logger = CapturingLogger()
    TokenCounter().process_response_usage(
        usage={"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.007},
        logger=logger,
        cost_note="off-peak x0.5 @ 02:00 UTC",
    )

    assert len(logger.lines) == 1
    assert logger.lines[0] == (
        "Model call: 10 in + 5 out = 15 tokens, $0.007000 (off-peak x0.5 @ 02:00 UTC)"
    )

@pytest.mark.parametrize("value,expected", [(None, "full"), ("full", "full"), (" FULL ", "full"), ("low", "low"), ("medium", "medium"), ("high", "high")])
def test_model_verbosity_full_default_and_normalization(tmp_path, monkeypatch, value, expected):
    ini = tmp_path / "config.ini"
    setting = f"model_verbosity = {value}\n" if value is not None else ""
    ini.write_text(REQUIRED_GENERAL + "[ai_providers]\nprovider = custom\ncustom_base_url = http://localhost:1234/v1\n[model_config]\nmax_tokens = 32768\n" + setting, encoding="utf-8")
    monkeypatch.setattr(loader, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(loader, "CONFIG_FILES", ("config.ini",))
    monkeypatch.setattr(loader, "KEYS_ENV_PATH", tmp_path / "missing.env")
    with patch.dict(os.environ, {}, clear=True):
        assert Config().MODEL_VERBOSITY == expected


def test_api_usage_is_recorded_without_local_retokenization(monkeypatch):
    counter = TokenCounter()
    def reject_local_count(*args, **kwargs):
        raise AssertionError("Actual API usage must not be replaced with a tiktoken estimate")
    monkeypatch.setattr(counter, "count_tokens", reject_local_count)
    counter.process_response_usage(
        {"prompt_tokens": 1234, "completion_tokens": 567, "cost": 0.0123},
    )
    stats = counter.get_usage_stats()
    assert stats["prompt"] == 1234 and stats["completion"] == 567 and stats["total"] == 1801


@pytest.mark.parametrize("value,expected", [("24", 24.0), (0.5, 0.5)])
def test_market_refresh_hours_accepts_a_positive_number(value, expected) -> None:
    config = config_with({"exchanges": {"market_refresh_hours": value}})
    assert config.MARKET_REFRESH_HOURS == pytest.approx(expected)


@pytest.mark.parametrize("value", ["0", "-1", "abc", "nan", "inf", True])
def test_market_refresh_hours_rejects_zero_or_invalid(value) -> None:
    config = config_with({"exchanges": {"market_refresh_hours": value}})
    with pytest.raises(ValueError):
        _ = config.MARKET_REFRESH_HOURS


class TestReferenceExitCheckCadence:
    def test_the_default_is_ten_seconds(self) -> None:
        assert config_with({}).REFERENCE_EXIT_CHECK_SECONDS == 10.0

    @pytest.mark.parametrize(
        "value,expected",
        [("0", 0.0), ("2", 2.0), ("10", 10.0), ("120", 120.0), (15, 15.0), ("7.5", 7.5)],
    )
    def test_bounded_values_are_accepted(self, value, expected) -> None:
        config = config_with({"risk_management": {"reference_exit_check_seconds": value}})
        assert config.REFERENCE_EXIT_CHECK_SECONDS == pytest.approx(expected)

    @pytest.mark.parametrize(
        "value", ["1", "1.9", "120.1", "-5", "", "abc", "nan", "inf", True, None]
    )
    def test_anything_else_is_a_configuration_error(self, value) -> None:
        config = config_with({"risk_management": {"reference_exit_check_seconds": value}})
        with pytest.raises(ValueError):
            config.REFERENCE_EXIT_CHECK_SECONDS


class TestBreakevenProgress:
    def test_the_default_is_half(self) -> None:
        assert config_with({}).SL_BREAKEVEN_PROGRESS == 0.5

    @pytest.mark.parametrize(
        "value,expected", [("0", 0.0), ("0.3", 0.3), ("1", 1.0), (0.999, 0.999)]
    )
    def test_bounded_values_are_accepted(self, value, expected) -> None:
        config = config_with({"risk_management": {"sl_breakeven_progress": value}})
        assert config.SL_BREAKEVEN_PROGRESS == pytest.approx(expected)

    @pytest.mark.parametrize("value", ["-0.1", "1.01", "", "abc", "nan", "inf", True])
    def test_anything_else_is_a_configuration_error(self, value) -> None:
        config = config_with({"risk_management": {"sl_breakeven_progress": value}})
        with pytest.raises(ValueError):
            config.SL_BREAKEVEN_PROGRESS


class TestProfitLockConfig:
    def test_it_is_enabled_by_default(self) -> None:
        assert config_with({}).SL_PROFIT_LOCK_ENABLED is True

    @pytest.mark.parametrize(("value", "expected"), [("true", True), ("false", False), (True, True), (False, False)])
    def test_boolean_values_are_accepted(self, value, expected) -> None:
        config = config_with({"risk_management": {"sl_profit_lock_enabled": value}})
        assert config.SL_PROFIT_LOCK_ENABLED is expected

    @pytest.mark.parametrize("value", ["maybe", "2", "", None])
    def test_anything_else_is_a_configuration_error(self, value) -> None:
        config = config_with({"risk_management": {"sl_profit_lock_enabled": value}})
        with pytest.raises(ValueError):
            _ = config.SL_PROFIT_LOCK_ENABLED


class TestSlippage:
    def test_the_default_is_five_basis_points_per_side(self) -> None:
        assert config_with({}).SLIPPAGE_PERCENT == 0.0005

    @pytest.mark.parametrize("value,expected", [("0", 0.0), ("0.0005", 0.0005), (0.001, 0.001)])
    def test_bounded_values_are_accepted(self, value, expected) -> None:
        config = config_with({"demo_trading": {"slippage_percent": value}})
        assert config.SLIPPAGE_PERCENT == pytest.approx(expected)

    @pytest.mark.parametrize("value", ["-0.1", "1.01", "", "abc", "nan", "inf", True])
    def test_anything_else_is_a_configuration_error(self, value) -> None:
        config = config_with({"demo_trading": {"slippage_percent": value}})
        with pytest.raises(ValueError):
            _ = config.SLIPPAGE_PERCENT

    def test_the_real_ini_parser_keeps_the_slippage_fraction(self, tmp_path, monkeypatch) -> None:
        ini = _write_risk_ini(
            tmp_path, "[demo_trading]\nslippage_percent = 0.0005\n"
        )
        monkeypatch.setattr(loader, "KEYS_ENV_PATH", tmp_path / "missing.env")
        with patch.dict(os.environ, {}, clear=True):
            config = Config(config_paths=[ini])
        assert config.SLIPPAGE_PERCENT == pytest.approx(0.0005)


def _write_risk_ini(tmp_path, risk_section: str):
    ini = tmp_path / "candidate.ini"
    ini.write_text(
        REQUIRED_GENERAL
        + risk_section
        + "[ai_providers]\nprovider = custom\ncustom_base_url = http://localhost:1234/v1\n[model_config]\nmax_tokens = 2048\n",
        encoding="utf-8",
    )
    return ini


@pytest.mark.parametrize(("written", "expected"), [("0", 0.0), ("1", 1.0), ("0.50", 0.5)])
def test_breakeven_progress_boundaries_survive_the_real_ini_parser(
    tmp_path, monkeypatch, written, expected
):
    ini = _write_risk_ini(
        tmp_path, f"[risk_management]\nsl_breakeven_progress = {written}\n"
    )
    monkeypatch.setattr(loader, "KEYS_ENV_PATH", tmp_path / "missing.env")
    with patch.dict(os.environ, {}, clear=True):
        config = Config(config_paths=[ini])

    assert config.SL_BREAKEVEN_PROGRESS == pytest.approx(expected)


@pytest.mark.parametrize("written", ["1.01", "false", "abc", "-0.1"])
def test_an_invalid_breakeven_progress_stops_the_loader(tmp_path, monkeypatch, written):
    ini = _write_risk_ini(
        tmp_path, f"[risk_management]\nsl_breakeven_progress = {written}\n"
    )
    monkeypatch.setattr(loader, "KEYS_ENV_PATH", tmp_path / "missing.env")
    with patch.dict(os.environ, {}, clear=True), pytest.raises(RuntimeError):
        Config(config_paths=[ini])


@pytest.mark.parametrize(("written", "expected"), [("0", 0.0), ("1", 1.0)])
def test_risk_fraction_limits_survive_the_real_ini_parser(tmp_path, monkeypatch, written, expected):
    ini = _write_risk_ini(
        tmp_path,
        "[risk_management]\n"
        f"max_daily_loss_pct = {written}\n"
        f"max_portfolio_exposure_pct = {written}\n",
    )
    monkeypatch.setattr(loader, "KEYS_ENV_PATH", tmp_path / "missing.env")
    with patch.dict(os.environ, {}, clear=True):
        config = Config(config_paths=[ini])

    assert config.MAX_DAILY_LOSS_PCT == pytest.approx(expected)
    assert config.MAX_PORTFOLIO_EXPOSURE_PCT == pytest.approx(expected)


@pytest.mark.parametrize(("written", "expected"), [("0", 0), ("1", 1), ("3", 3)])
def test_risk_integer_limits_and_cooldown_survive_the_real_ini_parser(
    tmp_path, monkeypatch, written, expected
):
    ini = _write_risk_ini(
        tmp_path,
        "[risk_management]\n"
        f"max_open_positions = {written}\n"
        f"max_same_direction_positions = {written}\n"
        f"loss_streak_limit = {written}\n"
        f"loss_streak_cooldown_hours = {written}\n",
    )
    monkeypatch.setattr(loader, "KEYS_ENV_PATH", tmp_path / "missing.env")
    with patch.dict(os.environ, {}, clear=True):
        config = Config(config_paths=[ini])

    assert config.MAX_OPEN_POSITIONS == expected
    assert config.MAX_SAME_DIRECTION_POSITIONS == expected
    assert config.LOSS_STREAK_LIMIT == expected
    assert config.LOSS_STREAK_COOLDOWN_HOURS == expected


@pytest.mark.parametrize(
    "key",
    ["max_open_positions", "max_same_direction_positions", "loss_streak_limit"],
)
@pytest.mark.parametrize("written", ["-1", "2.5", "2.0", "abc", "true", "nan"])
def test_an_invalid_risk_integer_limit_stops_the_loader(tmp_path, monkeypatch, key, written):
    ini = _write_risk_ini(tmp_path, f"[risk_management]\n{key} = {written}\n")
    monkeypatch.setattr(loader, "KEYS_ENV_PATH", tmp_path / "missing.env")
    with patch.dict(os.environ, {}, clear=True), pytest.raises(
        RuntimeError, match=f"{key} must be a non-negative integer"
    ):
        Config(config_paths=[ini])


@pytest.mark.parametrize("written", ["-1", "2.5", "2.0", "abc", "true", "nan"])
def test_risk_integer_properties_reject_non_integers_without_rounding(written):
    config = config_with({"risk_management": {"max_open_positions": written}})
    with pytest.raises(ValueError, match="max_open_positions must be a non-negative integer"):
        _ = config.MAX_OPEN_POSITIONS


@pytest.mark.parametrize(("written", "expected"), [("0", 0), ("3", 3)])
def test_risk_integer_properties_accept_non_negative_integers(written, expected):
    config = config_with({"risk_management": {"max_open_positions": written}})
    assert config.MAX_OPEN_POSITIONS == expected


@pytest.mark.parametrize(
    ("written", "expected"),
    [("off", "off"), ("high", "high"), ("", None)],
)
def test_commandcode_reasoning_effort_survives_the_real_ini_parser(
    tmp_path, monkeypatch, written, expected
):
    ini = tmp_path / "candidate.ini"
    ini.write_text(
        REQUIRED_GENERAL
        + "[ai_providers]\nprovider = custom\ncustom_base_url = http://localhost:1234/v1\n"
        + "commandcode_model = deepseek/deepseek-v4.1-flash\n"
        + "[model_config]\nmax_tokens = 2048\n"
        + f"commandcode_reasoning_effort = {written}\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(loader, "KEYS_ENV_PATH", tmp_path / "missing.env")
    with patch.dict(os.environ, {}, clear=True):
        config = Config(config_paths=[ini])

    assert config.get_model_config("deepseek/deepseek-v4.1-flash").get("reasoning_effort") == expected


def test_config_reads_an_explicit_path_without_touching_the_default(tmp_path, monkeypatch):
    ini = tmp_path / "candidate.ini"
    ini.write_text(
        REQUIRED_GENERAL
        + "[ai_providers]\nprovider = custom\ncustom_base_url = http://localhost:1234/v1\n[model_config]\nmax_tokens = 2048\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(loader, "KEYS_ENV_PATH", tmp_path / "missing.env")
    with patch.dict(os.environ, {}, clear=True):
        config = Config(config_paths=[ini])

    assert config.CRYPTO_PAIR == "BTC/USDC"
    assert config.PROVIDER == "custom"
    assert config.TIMEFRAME == "4h"
    assert config.get_config("model_config", "max_tokens") == 2048


def test_config_merges_sections_across_files(tmp_path, monkeypatch):
    first = tmp_path / "first.ini"
    second = tmp_path / "second.ini"
    first.write_text(
        "[general]\ncrypto_pairs = BTC/USDC\ntimeframes = 4h\ncandle_limit = 999\n"
        "ai_chart_candle_limit = 125\nmarket_type = spot\n",
        encoding="utf-8",
    )
    second.write_text(
        "[ai_providers]\nprovider = custom\ncustom_base_url = http://localhost:1234/v1\n"
        "[model_config]\nmax_tokens = 2048\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(loader, "KEYS_ENV_PATH", tmp_path / "missing.env")
    with patch.dict(os.environ, {}, clear=True):
        config = Config(config_paths=[first, second])

    assert config.CRYPTO_PAIR == "BTC/USDC"
    assert config.PROVIDER == "custom"
    assert config.get_config("model_config", "max_tokens") == 2048


def test_config_names_a_missing_file(tmp_path, monkeypatch):
    first = tmp_path / "first.ini"
    first.write_text("[general]\ncrypto_pairs = BTC/USDC\n", encoding="utf-8")
    missing = tmp_path / "second.ini"
    monkeypatch.setattr(loader, "KEYS_ENV_PATH", tmp_path / "missing.env")
    with patch.dict(os.environ, {}, clear=True), pytest.raises(FileNotFoundError, match="second\\.ini"):
        Config(config_paths=[first, missing])


def test_config_rejects_a_section_in_two_files(tmp_path, monkeypatch):
    first = tmp_path / "first.ini"
    second = tmp_path / "second.ini"
    first.write_text("[general]\ncrypto_pairs = BTC/USDC\n", encoding="utf-8")
    second.write_text("[general]\ncrypto_pairs = ETH/USDC\n", encoding="utf-8")
    monkeypatch.setattr(loader, "KEYS_ENV_PATH", tmp_path / "missing.env")
    with patch.dict(os.environ, {}, clear=True), pytest.raises(RuntimeError, match="first\\.ini.*second\\.ini"):
        Config(config_paths=[first, second])


@pytest.mark.parametrize(("raw", "expected"), [
    ('{"CommandCode-Session-Id": "llm-trader-bot"}', {"CommandCode-Session-Id": "llm-trader-bot"}),
    (' { "X-Test" : " a b " } ', {"X-Test": "a b"}),
    ("", {}),
    ("{}", {}),
])
def test_custom_headers_parse_a_json_object(raw: str, expected: dict[str, str]) -> None:
    assert Config._parse_custom_headers(raw) == expected


@pytest.mark.parametrize("raw", [
    "not-json",
    json.dumps(["X-Test"]),
    json.dumps({"Bad Name": "x"}),
    json.dumps({"X-Test": 1}),
    json.dumps({"X-Test": "   "}),
    json.dumps({"X-Test": "line\nbreak"}),
    json.dumps({"X-Test": "x", "x-test": "y"}),
    json.dumps({"X-Test": "x" * 4097}),
    json.dumps({"X-Test:evil": "x"}),
    '{"X-Test": "a", "X-Test": "b"}',
    '{"X-Test\\n": "a"}',
    '{"X-Test": {"nested": "x"}}',
])
def test_custom_headers_reject_invalid_names_or_values(raw: str) -> None:
    with pytest.raises(ValueError, match="custom_headers"):
        Config._parse_custom_headers(raw)


def test_the_ini_loader_parses_custom_headers_with_commas_and_colons(tmp_path, monkeypatch) -> None:
    config_path = tmp_path / "config.ini"
    config_path.write_text(
        '[ai_providers]\ncustom_headers = {"CommandCode-Session-Id": "llm-trader:abc,def"}\n',
        encoding="utf-8",
    )
    config = Config.__new__(Config)
    config._config_data = {}
    config._config_paths = [config_path]
    config._load_ini_config()

    assert config.CUSTOM_HEADERS == {"CommandCode-Session-Id": "llm-trader:abc,def"}
