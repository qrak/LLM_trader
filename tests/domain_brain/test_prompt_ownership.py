from __future__ import annotations

import re

import pytest

from tests.conftest import make_config
from tests.domain_brain.test_prompt_template import SYMBOL, assert_absent, make_manager

OWNED_RULE_FRAGMENTS = (
    "quantity = (available_capital",
    "DECIDE ON THE LATEST CLOSED CANDLE",
    "Indicators on CLOSED CANDLES ONLY",
    "your ratio is not the source of truth",
    "omit hypothetical numeric R/R and stop-distance multiples of ATR",
)

REMOVED_RESTATEMENTS = (
    "QUANTITY CALCULATION",
    "Recent Trading History",
    "do not quote a hypothetical ratio",
)

SECTION_LEVELS = {
    "Last Closed Candle": "###",
    "Regime Inputs": "###",
    "Indicators": "###",
    "Price Level Ladder": "###",
    "Windows": "###",
    "Higher Timeframe": "###",
    "Detected Patterns": "###",
    "Raw OHLCV": "##",
    "TRADING COSTS": "##",
    "PAYOFF TABLE": "##",
}

VERBOSITIES = ("low", "medium", "high", "full")


def static_prompt(verbosity: str) -> str:

    manager = make_manager(make_config(RESEARCH_TEAM_ENABLED=True, MODEL_VERBOSITY=verbosity))
    return "\n".join((
        manager.build_system_prompt(SYMBOL, model_verbosity=verbosity),
        manager.build_decision_rules(model_verbosity=verbosity),
        manager.build_analysis_steps(SYMBOL),
        manager.build_response_template(model_verbosity=verbosity),
    ))


@pytest.mark.parametrize("verbosity", VERBOSITIES)
def test_every_rule_has_exactly_one_owner(verbosity):

    prompt = static_prompt(verbosity)
    duplicated = {
        fragment: prompt.count(fragment)
        for fragment in OWNED_RULE_FRAGMENTS
        if prompt.count(fragment) != 1
    }

    assert not duplicated, f"rules without exactly one home: {duplicated}"


@pytest.mark.parametrize("verbosity", VERBOSITIES)
def test_removed_restatements_do_not_come_back(verbosity):

    assert_absent(static_prompt(verbosity), REMOVED_RESTATEMENTS)


@pytest.mark.parametrize(("name", "level"), sorted(SECTION_LEVELS.items()))
def test_section_references_use_the_rendered_heading_level(name, level):

    prompt = static_prompt("medium")
    rendered = re.compile(rf"(?<!#){re.escape(level)} {re.escape(name)}(?![\w])")
    wrong = "##" if level == "###" else "###"
    wrong_rendered = re.compile(rf"(?<!#){re.escape(wrong)} {re.escape(name)}(?![\w])")

    assert rendered.search(prompt), name
    assert not wrong_rendered.search(prompt), name
