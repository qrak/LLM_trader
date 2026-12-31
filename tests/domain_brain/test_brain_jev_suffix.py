import json

import pytest

from src.trading.brain_context import BrainContextProvider


@pytest.mark.parametrize(("raw", "expected"), [
    ({"mistake_type": "unconfirmed", "stop_origin": "bot"}, " [Jev: model_mistake=unconfirmed, source=bot]"),
    ({"mistake_type": "stop_too_tight", "mistake_confidence": 0.52, "process_valid": 0.61, "lesson_actionable": 0.8, "lesson_consistent": 0.79}, " [Jev: model_mistake=unconfirmed, process=0.61, actionable=0.80, consistent=0.79]"),
    ({"mistake_type": "stop_too_tight", "stop_origin": "bot", "process_valid": 0.61}, " [Jev: model_mistake=unconfirmed, source=bot, process=0.61]"),
    ({"mistake_type": "stop_too_tight", "stop_origin": "unknown", "mistake_confidence": 0.52}, " [Jev: model_mistake=unconfirmed]"),
    ({"mistake_type": "stop_too_tight", "stop_origin": "model", "mistake_confidence": 0.52}, " [Jev: mistake=stop_too_tight@0.52]"),
    ({"mistake_type": "chased_entry", "stop_origin": "bot", "mistake_confidence": 0.7}, " [Jev: mistake=chased_entry@0.70]"),
])
def test_jev_suffix_stop_attribution(raw, expected):
    assert BrainContextProvider._jev_suffix(json.dumps(raw)) == expected


def test_jev_suffix_non_stop_has_no_attribution_requirement():
    assert BrainContextProvider._jev_suffix({"mistake_type": "chased_entry", "stop_origin": "unknown"}) == " [Jev: mistake=chased_entry]"


class _JournalRepo:
    def __init__(self, rows):
        self.rows = rows

    def get_recent_post_mortems(self, limit=5):
        return self.rows[:limit]


def _journal_row(jev_classification):
    return {
        "verdict": "profit_giveback",
        "created_at": "2026-12-30 02:32:08",
        "pnl_pct": -0.02,
        "symbol": "BTC/USDC",
        "lesson_learned": "Keep the lesson.",
        "jev_classification": jev_classification,
    }


def test_trade_journal_explains_jev_suffix_fields():
    row = _journal_row(json.dumps({
        "mistake_type": "stop_too_tight",
        "mistake_confidence": 0.52,
        "process_valid": 0.61,
        "lesson_actionable": 0.8,
        "lesson_consistent": 0.79,
    }))
    provider = BrainContextProvider(None, None, post_mortem_repo=_JournalRepo([row]))
    context = provider._build_trade_journal_context(None)
    assert BrainContextProvider.JEV_SUFFIX_LEGEND in context
    assert "[Jev: model_mistake=unconfirmed, process=0.61, actionable=0.80, consistent=0.79]" in context


def test_trade_journal_omits_jev_legend_without_label():
    provider = BrainContextProvider(None, None, post_mortem_repo=_JournalRepo([_journal_row(None)]))
    context = provider._build_trade_journal_context(None)
    assert BrainContextProvider.JEV_SUFFIX_LEGEND not in context
