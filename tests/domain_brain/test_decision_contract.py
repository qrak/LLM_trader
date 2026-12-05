

import json
from pathlib import Path

import pytest

from src.analyzer.decision_contract import validate_decision_payload

FIXTURES = sorted((Path(__file__).parent.parent / "fixtures" / "decisions").glob("*.json"))


def _payload(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))["payload"]


def test_fixtures_are_present():

    assert len(FIXTURES) >= 5


@pytest.mark.parametrize("path", FIXTURES, ids=[path.stem for path in FIXTURES])
def test_recorded_payloads_satisfy_the_contract(path: Path):
    assert validate_decision_payload(_payload(path)) == []


def test_missing_take_profit_is_named():
    problems = validate_decision_payload({
        "analysis": {
            "signal": "BUY", "confidence": 70, "entry_price": 100.0,
            "stop_loss": 95.0, "take_profit": None, "risk_reward_ratio": 2.0,
            "position_size": 0.05,
        }
    })

    assert any("take_profit" in problem for problem in problems)


def test_inverted_buy_levels_are_named():
    problems = validate_decision_payload({
        "analysis": {
            "signal": "BUY", "confidence": 70, "entry_price": 100.0,
            "stop_loss": 105.0, "take_profit": 95.0, "risk_reward_ratio": 1.0,
            "position_size": 0.05,
        }
    })

    assert any("stop_loss < entry_price < take_profit" in problem for problem in problems)


def test_unknown_signal_is_named():
    problems = validate_decision_payload({"analysis": {"signal": "MAYBE", "confidence": 10}})

    assert any("analysis.signal" in problem for problem in problems)


@pytest.mark.parametrize("confidence", [None, -1, 101, 55.5], ids=["missing", "negative", "above-100", "float"])
def test_confidence_outside_the_schema_is_named(confidence):
    analysis = {"signal": "HOLD"} if confidence is None else {"signal": "HOLD", "confidence": confidence}

    assert validate_decision_payload({"analysis": analysis}) == ["analysis.confidence must be an integer 0..100"]


@pytest.mark.parametrize("confidence", [0, 55, 100])
def test_confidence_inside_the_schema_passes(confidence):
    assert validate_decision_payload({"analysis": {"signal": "HOLD", "confidence": confidence}}) == []


def test_update_without_new_levels_is_named():
    problems = validate_decision_payload({"analysis": {"signal": "UPDATE", "confidence": 60}})

    assert problems == ["UPDATE requires a new stop_loss or take_profit"]


def test_bool_confidence_is_refused():
    problems = validate_decision_payload({"analysis": {"signal": "HOLD", "confidence": True}})

    assert any("confidence" in problem for problem in problems)


def test_non_object_payload_is_refused():
    assert validate_decision_payload(None) == ["payload must be an object"]


@pytest.mark.parametrize(
    "entry, stop, target",
    [(110.0, 100.0, 105.0), (95.0, 100.0, 105.0)],
    ids=["entry-above-target", "entry-below-stop"],
)
def test_buy_levels_must_bracket_the_entry_not_just_order_the_brackets(
    entry: float, stop: float, target: float
) -> None:

    problems = validate_decision_payload({
        "analysis": {
            "signal": "BUY", "confidence": 70, "entry_price": entry,
            "stop_loss": stop, "take_profit": target, "risk_reward_ratio": 1.0,
            "position_size": 0.05,
        }
    })

    assert any("stop_loss < entry_price < take_profit" in problem for problem in problems)


def test_position_size_above_one_is_refused():

    problems = validate_decision_payload({
        "analysis": {
            "signal": "BUY", "confidence": 70, "entry_price": 100.0,
            "stop_loss": 95.0, "take_profit": 110.0, "risk_reward_ratio": 2.0,
            "position_size": 5.0,
        }
    })

    assert any("position_size" in problem for problem in problems)

