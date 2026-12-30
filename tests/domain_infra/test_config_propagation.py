

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from scripts.check_hardcoded_values import PROJECT_ROOT, HardcodedValueChecker
from src.analyzer.analysis_engine import AnalysisEngine
from src.analyzer.market_data_collector import MarketDataCollector
from src.analyzer.market_metrics_calculator import MarketMetricsCalculator
from src.analyzer.prompts.prompt_builder import PromptBuilder
from src.analyzer.prompts.template_manager import TemplateManager
from src.config import loader
from src.config.loader import Config
from src.notifiers.filehandler import DiscordFileHandler
from src.rag.local_taxonomy import LocalTaxonomyProvider
from src.rag.market_components.market_data_fetcher import MarketDataFetcher
from src.trading.brain_context import BrainContextProvider
from src.trading.regime_risk_profile import RegimeRiskProfile, RegimeRiskProfileSelector
from src.utils.timeframe_validator import TimeframeValidator
from tests.conftest import null_logger

CONFIGURED_FRAMES = [
    ("6h", 360),
    ("12h", 720),
    ("1d", 1440),
]


def write_config(
    tmp_path: Path,
    timeframe: str,
    interval: str = "15m",
    max_position_size: str | None = None,
    pair: str = "BTC/USDC",
) -> Path:
    ini = tmp_path / "config.ini"
    position_cap = (
        f"max_position_size = {max_position_size}\n" if max_position_size is not None else ""
    )
    ini.write_text(
        "[general]\n"
        f"crypto_pairs = {pair}\n"
        f"timeframes = {timeframe}\n"
        "candle_limit = 999\n"
        "ai_chart_candle_limit = 125\n"
        "market_type = spot\n"
        "timezone = UTC\n"
        "[ai_providers]\n"
        "provider = custom\ncustom_base_url = http://localhost:1234/v1\n"
        "[model_config]\n"
        "max_tokens = 1024\n"
        "[risk_management]\n"
        "stop_loss_type = hard\n"
        f"stop_loss_check_interval = {interval}\n"
        "take_profit_type = hard\n"
        f"take_profit_check_interval = {interval}\n"
        f"{position_cap}",
        encoding="utf-8",
    )
    return ini


@pytest.fixture
def build_config(tmp_path, monkeypatch):
    def build(
        timeframe: str = "6h",
        interval: str = "15m",
        max_position_size: str | None = None,
        pair: str = "BTC/USDC",
    ) -> Config:
        write_config(tmp_path, timeframe, interval, max_position_size, pair)
        monkeypatch.setattr(loader, "CONFIG_DIR", tmp_path)
        monkeypatch.setattr(loader, "CONFIG_FILES", ("config.ini",))
        monkeypatch.setattr(loader, "KEYS_ENV_PATH", tmp_path / "missing.env")
        with patch.dict(os.environ, {}, clear=True):
            return Config()

    return build


@pytest.mark.parametrize(("timeframe", "minutes"), CONFIGURED_FRAMES)
def test_the_configured_frame_and_its_minutes_come_from_the_ini(build_config, timeframe, minutes):
    config = build_config(timeframe)

    assert config.TIMEFRAME == timeframe
    assert config.TIMEFRAME_MINUTES == minutes


def frame_tokens(text: str) -> set[str]:

    return {
        frame
        for frame in TimeframeValidator.SUPPORTED_TIMEFRAMES
        if re.search(rf"(?<![A-Za-z0-9_]){re.escape(frame)}(?![A-Za-z0-9_])", text)
    }


def test_the_complete_system_prompt_carries_the_configured_frame_and_no_other(build_config):

    config = build_config("6h")
    manager = TemplateManager(config, null_logger(), TimeframeValidator)

    prompt = manager.build_system_prompt()

    assert prompt.count("## ACTIVE PARAMETERS\n") == 1
    assert re.search(r"\b6h\b", prompt)
    assert not re.search(r"\b4h\b", prompt)
    assert not re.search(r"\b1h\b", prompt)


@pytest.mark.parametrize("timeframe", ["15m", "1h", "6h", "12h", "1d"])
def test_the_response_contract_names_only_the_configured_frame(build_config, timeframe):

    config = build_config(timeframe)
    manager = TemplateManager(config, null_logger(), TimeframeValidator)

    template = manager.build_response_template()
    prompt = manager.build_system_prompt()

    assert frame_tokens(template) == set()
    assert "<PRIMARY_TIMEFRAME>" in template
    assert f"- PRIMARY_TIMEFRAME = {timeframe}" in prompt
    assert "strength_4h" not in template


def test_the_response_contract_names_the_configured_symbol(build_config):

    manager = TemplateManager(
        build_config("6h", pair="ETH/USDT"), null_logger(), TimeframeValidator
    )

    template = manager.build_response_template()
    prompt = manager.build_system_prompt()

    assert '"symbol": "<SYMBOL>"' in template
    assert "ETH/USDT" not in template
    assert "- SYMBOL = ETH/USDT" in prompt
    assert "BTC/USDC" not in template


def test_the_taxonomy_provider_refuses_to_invent_a_path():

    with pytest.raises(TypeError):
        LocalTaxonomyProvider(null_logger())  # type: ignore[call-arg]


def test_the_tracked_message_store_refuses_to_invent_a_path():

    with pytest.raises(TypeError):
        DiscordFileHandler(bot=MagicMock(), logger=MagicMock(), config=MagicMock())  # type: ignore[call-arg]


def test_previous_snapshot_labels_the_configured_frame(build_config):

    config = build_config("6h")
    manager = TemplateManager(config, null_logger(), TimeframeValidator)
    prior = json.dumps({
        "analysis": {
            "trend": {
                "direction": "BULLISH",
                "strength_primary": 70,
                "strength_daily": 55,
                "timeframe_alignment": "ALIGNED",
            },
        },
    })

    prompt = manager.build_history_section(previous_response=f"1) MARKET STRUCTURE: prior\n```json\n{prior}\n```"
    )

    assert "- Trend: BULLISH | 6h: 70 | daily: 55 | alignment: ALIGNED" in prompt
    assert "4h: 70" not in prompt


def prompt_builder_arguments(config: Config) -> dict:
    return {
        "logger": null_logger(),
        "config": config,
        "format_utils": MagicMock(),
        "overview_formatter": MagicMock(),
        "long_term_formatter": MagicMock(),
        "technical_formatter": MagicMock(),
        "market_formatter": MagicMock(),
        "ohlcv_formatter": MagicMock(),
        "timeframe_validator": TimeframeValidator,
        "template_manager": TemplateManager(config, null_logger(), TimeframeValidator),
        "level_ladder_formatter": MagicMock(),
    }


def test_the_prompt_builder_resolves_the_frame_from_config(build_config):
    config = build_config("6h")
    builder = PromptBuilder(**prompt_builder_arguments(config))

    assert builder.timeframe == "6h"
    assert builder._supplied_windows() == "24h, 2d, 3d, 7d, 30d of 6h candles and 180d of daily candles"


def test_the_prompt_builder_refuses_to_invent_a_frame():
    with pytest.raises(ValueError, match="timeframe is required"):
        PromptBuilder(
            logger=null_logger(),
            format_utils=MagicMock(),
            overview_formatter=MagicMock(),
            long_term_formatter=MagicMock(),
            technical_formatter=MagicMock(),
            market_formatter=MagicMock(),
        )


def test_the_prompt_builder_refuses_to_invent_minutes_per_candle(build_config):
    arguments = prompt_builder_arguments(build_config("6h"))
    arguments.pop("timeframe_validator")

    with pytest.raises(ValueError, match="timeframe_validator is required"):
        PromptBuilder(**arguments)


def test_the_data_collector_refuses_to_invent_a_frame():
    collector = MarketDataCollector(null_logger(), MagicMock())

    with pytest.raises(TypeError):
        collector.initialize(MagicMock(), "BTC/USDC", MagicMock())  # type: ignore[call-arg]


def test_the_data_collector_keeps_the_frame_it_was_given():
    collector = MarketDataCollector(null_logger(), MagicMock())

    collector.initialize(MagicMock(), "BTC/USDC", MagicMock(), timeframe="6h")

    assert collector.timeframe == "6h"


def test_period_metrics_refuse_a_context_without_a_frame():
    calculator = MarketMetricsCalculator(null_logger())
    context = SimpleNamespace(ohlcv_candles=np.zeros((100, 6)), timeframe=None)

    with pytest.raises(ValueError, match="context.timeframe is required"):
        calculator.update_period_metrics(context)


def test_an_exit_interval_longer_than_the_frame_is_rejected_at_load(tmp_path, monkeypatch):
    write_config(tmp_path, "1h", interval="4h")
    monkeypatch.setattr(loader, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(loader, "CONFIG_FILES", ("config.ini",))
    monkeypatch.setattr(loader, "KEYS_ENV_PATH", tmp_path / "missing.env")

    with patch.dict(os.environ, {}, clear=True), pytest.raises(ValueError, match="must not be greater than timeframe"):
        Config()


def make_engine(config: Config, logger) -> AnalysisEngine:
    return AnalysisEngine(
        logger,
        MagicMock(),
        MagicMock(),
        MagicMock(),
        config,
        technical_calculator=MagicMock(),
        pattern_analyzer=MagicMock(),
        prompt_builder=MagicMock(),
        data_collector=MagicMock(),
        metrics_calculator=MagicMock(),
        result_processor=MagicMock(),
        chart_generator=MagicMock(),
    )


def test_the_engine_uses_the_configured_frame_when_none_is_passed(build_config):
    engine = make_engine(build_config("6h"), MagicMock())

    engine.initialize_for_symbol("BTC/USDC", SimpleNamespace(name="binance", timeframes={}))

    assert engine.context is not None
    assert engine.context.timeframe == "6h"


def test_the_engine_logs_an_override_instead_of_swallowing_it(build_config):
    logger = MagicMock()
    engine = make_engine(build_config("6h"), logger)

    engine.initialize_for_symbol("BTC/USDC", SimpleNamespace(name="binance", timeframes={}), timeframe="4h")

    assert engine.context is not None
    assert engine.context.timeframe == "4h"
    assert any("Timeframe override" in str(call) for call in logger.warning.call_args_list)


def test_the_engine_refuses_an_unsupported_override(build_config):
    engine = make_engine(build_config("6h"), MagicMock())

    with pytest.raises(ValueError, match="Unsupported timeframe"):
        engine.initialize_for_symbol("BTC/USDC", SimpleNamespace(name="binance", timeframes={}), timeframe="13h")


def test_the_prompt_sizing_cap_is_the_configured_one(build_config):

    rules = TemplateManager(
        build_config("6h", max_position_size="0.05"), null_logger(), TimeframeValidator
    ).build_decision_rules()

    assert "AGGRESSIVE 5% / NEUTRAL 5% / CONSERVATIVE 5%" in rules
    assert "fallback 0.05 (5%) if no profile" in rules
    assert "capped by max_position_size" in rules
    assert "AGGRESSIVE 10%" not in rules


def test_the_prompt_sizing_cap_is_unchanged_when_the_config_does_not_bind(build_config):

    rules = TemplateManager(
        build_config("6h"), null_logger(), TimeframeValidator
    ).build_decision_rules()

    assert "AGGRESSIVE 10% / NEUTRAL 8% / CONSERVATIVE 5%" in rules
    assert "capped by max_position_size" not in rules


def test_an_unusable_position_cap_is_not_replaced_by_a_plausible_one(build_config):
    manager = TemplateManager(
        build_config("6h", max_position_size="0"), null_logger(), TimeframeValidator
    )

    with pytest.raises(ValueError, match="MAX_POSITION_SIZE"):
        manager.build_decision_rules()


@pytest.mark.parametrize("profile", list(RegimeRiskProfile), ids=lambda profile: profile.value)
def test_the_risk_profile_context_names_the_effective_cap(profile):
    text = RegimeRiskProfileSelector.build_profile_context(
        profile, "test reason", max_position_size=0.05
    )

    assert "max position 5%" in text
    multiplier = RegimeRiskProfileSelector.get_sl_multiplier(profile)
    assert f"SL beyond structure, fallback {multiplier:g}x ATR capped at 10% of entry when no level exists" in text


def test_the_neutral_profile_description_covers_ranging_with_normal_volatility():
    text = RegimeRiskProfileSelector.build_profile_context(
        RegimeRiskProfile.NEUTRAL, "Choppiness 64.3 (ranging); ATR 3.4%"
    )

    assert "NEUTRAL — trending, transitional, or ranging market with normal volatility." in text


def test_the_brain_context_provider_forwards_the_configured_cap():
    memory = MagicMock()
    memory.trade_count = 0
    provider = BrainContextProvider(
        vector_memory=memory,
        exit_profiles=MagicMock(),
        max_position_size=0.05,
    )

    text = provider._build_regime_risk_profile_context(choppiness=None, atr_percentage=2.0)

    assert "max position 5%" in text


def test_period_metrics_refuse_an_unknown_frame():

    calculator = MarketMetricsCalculator(null_logger())
    context = SimpleNamespace(ohlcv_candles=np.zeros((100, 6)), timeframe="13h")

    with pytest.raises(ValueError, match="13h"):
        calculator.update_period_metrics(context)


def write_gate_tree(root: Path, source: str, market_type: str = "spot") -> Path:
    config_dir = root / "config"
    config_dir.mkdir(parents=True, exist_ok=True)
    config_dir.joinpath("trading.ini.example").write_text(
        "[general]\n"
        "crypto_pairs = BTC/USDC\n"
        f"market_type = {market_type}\n"
        "[exchanges]\n"
        "supported = binance,kucoin\n",
        encoding="utf-8",
    )
    src = root / "src"
    src.mkdir(exist_ok=True)
    path = src / "sample.py"
    path.write_text(source, encoding="utf-8")
    return path


def test_the_repository_has_no_hardcoded_configured_values():
    assert HardcodedValueChecker(PROJECT_ROOT).check() == []


@pytest.mark.parametrize(
    ("literal", "kind"),
    [
        ("binance", "exchange"),
        ("BTC/USDC", "pair"),
        ("futures", "market type"),
    ],
)
def test_a_literal_configured_value_is_reported_with_file_line_and_value(tmp_path, literal, kind):
    write_gate_tree(tmp_path, f"VALUE = {literal!r}\n")

    violations = HardcodedValueChecker(tmp_path).check()

    assert violations == [
        f"src/sample.py:1: hardcoded {kind} {literal!r} must come from the configured value"
    ]


def test_docstrings_and_allowlisted_files_are_exempt(tmp_path):
    write_gate_tree(tmp_path, '"""binance BTC/USDC futures"""\n\ndef f():\n    """binance BTC/USDC"""\n    return 1\n')
    loader_path = tmp_path / "src" / "config" / "loader.py"
    loader_path.parent.mkdir(parents=True)
    loader_path.write_text("EXCHANGE = 'binance'\n", encoding="utf-8")

    violations = HardcodedValueChecker(tmp_path).check()

    assert violations == []


@pytest.mark.parametrize("literal", ["BTCUSDC", "SOL/USDT"])
def test_a_compact_or_any_exchange_pair_literal_is_reported(tmp_path, literal):
    write_gate_tree(tmp_path, f"PAIR = {literal!r}\n")

    violations = HardcodedValueChecker(tmp_path).check()

    assert violations == [
        f"src/sample.py:1: hardcoded pair {literal!r} must come from the configured value"
    ]


def test_market_data_fetcher_uses_the_configured_exchange_order():
    manager = MagicMock()
    manager.exchange_names = ["kucoin", "binance"]
    manager.exchanges = {
        "binance": MagicMock(has={"fetchTickers": True}),
        "kucoin": MagicMock(has={"fetchTickers": True}),
    }
    fetcher = MarketDataFetcher(MagicMock(), exchange_manager=manager, quote_currency="USDT")

    assert fetcher._select_exchange() is manager.exchanges["kucoin"]


@pytest.mark.parametrize("literal", ["4h", "15m"])
def test_a_timeframe_literal_is_reported(tmp_path, literal):
    write_gate_tree(tmp_path, f"FRAME = {literal!r}\n")

    violations = HardcodedValueChecker(tmp_path).check()

    assert violations == [
        f"src/sample.py:1: timeframe literal {literal!r} must come from Config.TIMEFRAME"
    ]


def test_the_timeframe_definition_file_is_exempt(tmp_path):
    write_gate_tree(tmp_path, "VALUE = 'UTC'\n")
    definition = tmp_path / "src" / "utils" / "timeframe_validator.py"
    definition.parent.mkdir(parents=True)
    definition.write_text("TIMEFRAMES = ('4h', '1h')\n", encoding="utf-8")

    violations = HardcodedValueChecker(tmp_path).check()

    assert violations == []


def test_a_configured_quote_fragment_in_an_fstring_is_reported(tmp_path):
    write_gate_tree(tmp_path, "SYMBOL = f'{coin}/USDC'\n")

    violations = HardcodedValueChecker(tmp_path).check()

    assert violations == [
        "src/sample.py:1: hardcoded quote fragment '/USDC' must come from the configured quote"
    ]


def test_a_whole_quote_string_literal_is_not_a_fragment(tmp_path):
    write_gate_tree(tmp_path, "QUOTE = 'USDC'\nPREFIX = '/USDC'\n")

    violations = HardcodedValueChecker(tmp_path).check()

    assert violations == []


def test_the_repository_has_no_hardcoded_timeframes_or_quote_fragments():
    assert HardcodedValueChecker(PROJECT_ROOT).check() == []
