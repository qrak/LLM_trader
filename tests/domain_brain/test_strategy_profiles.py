from __future__ import annotations

import re
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.analyzer.analysis_context import AnalysisContext
from src.analyzer.analysis_result_processor import AnalysisResultProcessor
from src.analyzer.formatters.level_ladder_formatter import PriceLevelLadderFormatter
from src.analyzer.nearest_level_validator import NearestLevelValidator
from src.analyzer.pattern_quality_scorer import PatternQualityScorer
from src.analyzer.prompts.template_manager import TemplateManager
from src.analyzer.risk_reward_validator import RiskRewardValidator
from src.analyzer.trend_validator import TrendValidator
from src.trading.strategy_profile import (
    normalize_strategy_profile,
    strategy_profile_policy,
)
from src.utils.format_utils import FormatUtils
from tests.conftest import make_config
from tests.domain_brain.test_prompt_template import make_manager


def render(profile: str, **overrides) -> str:
    return make_manager(make_config(STRATEGY_PROFILE=profile, **overrides)).build_system_prompt()


def test_default_and_current_render_the_full_current_policy():
    default = render("default")
    current = render("current")

    assert default == current
    assert "EV ENTRY GATE (new BUY/SELL):" in default
    assert "The bot forces HOLD on any BUY/SELL whose take-profit skips" in default
    assert "BUY/LONG is blocked" in default


@pytest.mark.parametrize("profile", ["classic", "minimal"])
def test_relaxed_profiles_have_no_blocking_ev_nearest_or_di_rules(profile):
    prompt = render(profile)

    for forbidden in (
        "EV ENTRY GATE (new BUY/SELL):",
        "The bot forces HOLD on any BUY/SELL whose take-profit skips",
        "These inputs are required for the EV entry gate.",
        "evaluate the scenarios under the EV entry gate",
        "BUY/LONG is blocked",
        "SELL/SHORT is blocked",
        "The blocked side is HOLD on new entries",
    ):
        assert forbidden not in prompt
    assert "EV DIAGNOSTICS (not an entry gate for this profile):" in prompt
    assert "does not block an entry in this profile" in prompt


def test_classic_and_minimal_are_distinct_policies():
    classic = render("classic")
    minimal = render("minimal")

    assert classic != minimal
    assert "CONFLUENCE COUNT:" in classic
    assert "In a TRENDING regime the nearest level is a waypoint" in classic
    assert "CONFLUENCE COUNT:" not in minimal
    assert "Regime table (first matching row wins):" not in minimal
    assert "No regime table, confluence quota, EV entry gate" in minimal
    assert "Nearest-level mismatches are diagnostics only" in minimal


@pytest.mark.parametrize("verbosity", ["low", "medium", "high", "full"])
def test_minimal_response_reasoning_and_pwin_are_neutral(verbosity):
    prompt = render("minimal", MODEL_VERBOSITY=verbosity)

    assert TemplateManager.MINIMAL_REASONING_SLOTS in prompt
    assert "regime: branch" not in prompt
    assert "(8) gates" not in prompt
    assert "Base it on confluences, regime and structure" not in prompt
    assert "Base it on direction, structure and invalidation;" in prompt
    assert '"confluence_factors"' in prompt
    assert '"ev_scenarios"' in prompt


@pytest.mark.parametrize("profile", ["default", "classic", "current"])
def test_full_and_classic_profiles_keep_existing_reasoning_and_pwin(profile):
    prompt = render(profile)

    assert TemplateManager.REASONING_SLOTS in prompt
    assert "Base it on confluences, regime and structure;" in prompt


@pytest.mark.parametrize("profile", ["default", "classic", "current", "minimal"])
def test_every_profile_shares_safety_rr_costs_and_json(profile):
    prompt = render(profile)

    for shared in (
        "Execution limits (hard):",
        "- SL distance <= 10% of entry; clamp any larger value to 10%.",
        "- TP distance <= 50% of entry; clamp any larger value to 50%.",
        "HARD RULE: BUY/SELL requires an SL that invalidates the thesis and a qualifying TP",
        "## Response Format",
        '"ev_scenarios"',
        '"analysis"',
        "RR_CHECK side=<LONG|SHORT>",
        "recomputes",
        "executable R/R",
    ):
        assert shared in prompt


@pytest.mark.parametrize("profile", ["default", "classic", "current", "minimal"])
def test_every_profile_resolves_placeholders_and_active_parameters(profile):
    prompt = render(profile)

    assert "{ev_" not in prompt
    assert "{entry_rr_rule}" not in prompt
    body, _, active = prompt.partition("## ACTIVE PARAMETERS")
    assert active
    tokens = set(re.findall(r"<([A-Z][A-Z0-9_]*)>", body))
    for token in tokens:
        assert f"- {token} = " in active, token


def test_prompt_metadata_exposes_strategy_profile():
    manager = make_manager(make_config(STRATEGY_PROFILE="classic"))

    assert manager.build_prompt_metadata()["strategy_profile"] == "classic"


def test_profile_resolution_and_policy_flags():
    assert normalize_strategy_profile("minimal") == "minimal"
    assert normalize_strategy_profile(None) == "default"
    assert strategy_profile_policy("default").nearest_tp_enforcement is True
    assert strategy_profile_policy("current").ev_gate_enabled is True
    for profile in ("classic", "minimal"):
        policy = strategy_profile_policy(profile)
        assert policy.ev_gate_enabled is False
        assert policy.nearest_tp_enforcement is False
        assert policy.transitional_di_enabled is False


def nearest_context(profile: str) -> AnalysisContext:
    return AnalysisContext(
        symbol="ETH/USDT",
        timeframe="1h",
        current_price=1474.42,
        strategy_profile=profile,
        technical_data={
            "atr": 15.0,
            "fib_pivot_s1": 1474.08,
            "pivot_s1": 1471.61,
            "basic_support": 1470.0,
            "sma_20": 1474.30,
            "fib_pivot_r1": 1480.86,
            "basic_resistance": 1493.0,
            "sma_200": 1485.0,
        },
    )


def nearest_processor(profile: str) -> AnalysisResultProcessor:
    processor = AnalysisResultProcessor(
        MagicMock(), MagicMock(), MagicMock(), MagicMock(), MagicMock(), MagicMock(),
        nearest_level_validator=NearestLevelValidator(PriceLevelLadderFormatter(FormatUtils())),
    )
    processor.context = nearest_context(profile)
    return processor


def skipped_tp_payload() -> dict:
    return {
        "analysis": {
            "signal": "SELL", "entry_price": 1474.42, "stop_loss": 1494.50,
            "take_profit": 1470.0, "position_size": 0.02, "quantity": 1.0,
        },
    }


@pytest.mark.parametrize("profile", ["classic", "minimal"])
def test_relaxed_profiles_record_nearest_mismatch_without_force_hold(profile):
    processor = nearest_processor(profile)
    payload = skipped_tp_payload()

    processor._validate_nearest_levels(payload)

    assert payload["analysis"]["signal"] == "SELL"
    assert payload["analysis"]["take_profit"] == 1470.0
    assert payload["analysis"]["entry_price"] == 1474.42
    mismatch = payload["analysis"]["nearest_level_check"]["mismatches"][0]
    assert mismatch["origin"] == "analysis"
    assert mismatch["claimed_tp"] == 1470.0
    processor.logger.warning.assert_not_called()
    processor.logger.info.assert_called_once()


@pytest.mark.parametrize("profile", ["default", "current"])
def test_full_policy_profiles_still_force_hold_on_skipped_nearest_tp(profile):
    processor = nearest_processor(profile)
    payload = skipped_tp_payload()

    processor._validate_nearest_levels(payload)

    assert payload["analysis"]["signal"] == "HOLD"
    assert payload["analysis"]["take_profit"] is None
    assert payload["analysis"]["entry_price"] is None
    processor.logger.warning.assert_called_once()


@pytest.mark.parametrize("profile", ["classic", "minimal"])
def test_rr_safety_validator_still_runs_for_relaxed_profiles(profile):
    model_manager = MagicMock()
    model_manager.send_prompt = AsyncMock(
        return_value='{"analysis": {"signal": "HOLD", "confidence": 50}}'
    )
    parser = MagicMock()
    parser.parse_ai_response.return_value = {"analysis": {"signal": "HOLD", "confidence": 50}}
    parser.validate_ai_response.return_value = True
    rr_validator = RiskRewardValidator()
    asserter = MagicMock(wraps=rr_validator.validate)
    rr_validator.validate = asserter
    processor = AnalysisResultProcessor(
        model_manager,
        MagicMock(),
        parser,
        TrendValidator(),
        PatternQualityScorer(),
        rr_validator,
    )
    processor.context = nearest_context(profile)
    processor.context.technical_data.update(atr=15.0, rsi=50.0, adx=20.0)

    import asyncio
    result = asyncio.run(processor.process_analysis("system", "prompt"))

    assert result["analysis"]["signal"] == "HOLD"
    asserter.assert_called_once()
    model_manager.send_prompt.assert_awaited_once()
