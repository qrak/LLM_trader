

import json
import os
import sqlite3
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import ValidationError

from scripts.migrate_post_mortem_conditions import PostMortemConditionMigrator
from src.managers.post_mortem_repository import PostMortemRepository
from src.trading.brain_context import BrainContextProvider
from src.trading.jev_lesson_classifier import JevLessonClassifier
from src.trading.post_mortem import (
    POST_MORTEM_SYSTEM_PROMPT,
    PostMortemResult,
    PostMortemService,
)
from tests.conftest import null_logger

VALID_RESPONSE = (
    '{"verdict": "good_exit", "llm_analysis": "Trade followed plan.", '
    '"expected_vs_actual": "Expected 75k, hit 71.2k stop.", '
    '"lesson_learned": "When trend reverses, honor the stop."}'
)

UNSAFE_LESSON = (
    "When entering a short mid-range with improving momentum and no confirmed lower-high rejection candle, "
    "either wait for a decisive close below the supply cluster or widen the stop beyond the confluence."
)

CORRECTED_LESSON = (
    "When a short entry at a lower-high rejection is mid-range while momentum is improving, require the next "
    "closed candle to stay below the supply/VWAP cluster; if price closes back above it, treat the rejection "
    "as failed rather than widening the stop."
)

PARSE_FAILURE_LOG = "Post-mortem: failed to parse LLM response (reason=%s) | preview: %s"

ENTRY_TIME = datetime(2026, 6, 17, 8, 0, 0, tzinfo=UTC)
EXIT_TIME = ENTRY_TIME + timedelta(hours=20)

POST_MORTEM_PAYLOAD = {
    "trade_id": 1,
    "symbol": "BTC/USDC",
    "direction": "LONG",
    "verdict": "overestimated_breakout",
    "llm_analysis": "Price rejected resistance twice before dropping. Entry was premature.",
    "expected_vs_actual": "Expected breakout above 72.5k, actual rejection and -3% drop.",
    "lesson_learned": "When price rejects a level twice, wait for confirmation before entering.",
    "pnl_pct": -3.2,
    "close_reason": "stop_loss",
}

JEV_CLASSIFICATION = {
    "model": "typesafe/jev-1.14.0",
    "mistake_type": "chased_entry",
    "mistake_confidence": 0.82,
    "stop_origin": "unknown",
    "process_valid": 0.15,
    "lesson_actionable": 0.9,
    "lesson_consistent": 0.95,
    "input_tokens": 120,
    "cost_usd": 0.0001,
    "latency_ms": 42,
    "error": None,
}


class FakeJevResponse:
    def __init__(self, **overrides):
        self.model = "typesafe/jev-1.14.0"
        self.answers = {
            "mistake_type": {"choice": "chased_entry", "confidence": 0.82},
            "process_valid": {"noul": 0.15},
            "lesson_actionable": {"noul": 0.9},
            "lesson_consistent": {"noul": 0.95},
        }
        self.input_tokens = 120
        self.cost_usd = 0.0001
        self.latency_ms = 42
        for key, value in overrides.items():
            setattr(self, key, value)

    def choice(self, name):
        return self.answers[name]["choice"]

    def choice_confidence(self, name):
        return self.answers[name]["confidence"]

    def noul(self, name):
        return self.answers[name]["noul"]


class FakeJevClient:
    def __init__(self, response=None, error=None):
        self.response = response or FakeJevResponse()
        self.error = error
        self.calls = []

    async def ask(self, state, questions):
        self.calls.append((state, questions))
        if self.error:
            raise RuntimeError(self.error)
        return self.response


def valid_payload(**overrides) -> dict:

    payload = {
        "verdict": "overestimated_breakout",
        "llm_analysis": "Price rejected resistance twice before dropping. Entry was premature.",
        "expected_vs_actual": "Expected breakout above 72.5k, actual rejection and -3% drop.",
        "lesson_learned": "When price rejects a level twice, wait for confirmation before entering.",
    }
    payload.update(overrides)
    return payload


def closed_position(**overrides) -> MagicMock:

    position = MagicMock()
    values = {
        "symbol": "BTC/USDC",
        "direction": "LONG",
        "entry_price": 72500.0,
        "stop_loss": 71200.0,
        "take_profit": 75000.0,
        "size_pct": 0.05,
        "confidence": "MEDIUM",
        "adx_at_entry": 28.0,
        "rsi_at_entry": 58.0,
        "trend_direction_at_entry": "BULLISH",
        "volatility_level": "MEDIUM",
        "rr_ratio_at_entry": 1.9,
        "max_drawdown_pct": -2.8,
            "max_profit_pct": 1.5,
            "atr_percentage_at_entry": 1.8,
            "conditions_at_entry": type("Conditions", (), {"choppiness": 55.0})(),
            "paper": False,
        "entry_time": ENTRY_TIME,
    }
    values.update(overrides)
    for key, value in values.items():
        setattr(position, key, value)
    return position


def decision(reasoning: str, price: float, timestamp: datetime) -> MagicMock:

    double = MagicMock()
    double.reasoning = reasoning
    double.price = price
    double.timestamp = timestamp
    double.stop_loss = None
    double.take_profit = None
    return double


def make_service(manager=None, parser=None, repository=None, jev_classifier=None) -> PostMortemService:

    service = PostMortemService(
        logger=MagicMock(),
        model_manager=manager or MagicMock(),
        unified_parser=parser or MagicMock(),
        repository=repository or MagicMock(),
        jev_classifier=jev_classifier,
    )
    return service


def make_repository(tmp_path, name: str = "trade_history.db") -> PostMortemRepository:

    return PostMortemRepository(logger=MagicMock(), db_path=str(tmp_path / name))


def test_post_mortem_result_rejects_empty_and_missing_required_fields():
    for field in ("verdict", "llm_analysis", "expected_vs_actual", "lesson_learned"):
        for bad_value in ("", None):
            with pytest.raises(ValidationError):
                PostMortemResult(**valid_payload(**{field: bad_value}))
        payload = valid_payload()
        del payload[field]
        with pytest.raises(ValidationError):
            PostMortemResult(**payload)


def test_post_mortem_result_accepts_valid_and_minimal_payloads():
    result = PostMortemResult(**valid_payload())
    assert result.verdict == "overestimated_breakout"
    assert result.llm_analysis
    assert result.expected_vs_actual
    assert result.lesson_learned

    minimal = PostMortemResult(verdict="a", llm_analysis="b", expected_vs_actual="c", lesson_learned="d")
    assert (minimal.verdict, minimal.llm_analysis, minimal.expected_vs_actual, minimal.lesson_learned) == (
        "a",
        "b",
        "c",
        "d",
    )

    for verdict in ("overestimated_breakout", "good_exit", "plan_followed", "premature_entry", "held_too_long"):
        assert PostMortemResult(**valid_payload(verdict=verdict)).verdict == verdict


def test_post_mortem_result_drops_unknown_fields():
    result = PostMortemResult(**valid_payload(extra_field="should be ignored"))

    assert "extra_field" not in result.model_dump()


def test_post_mortem_result_rejects_a_lesson_that_changes_protection():
    with pytest.raises(ValidationError, match="must not direct changes to protection or risk"):
        PostMortemResult(**valid_payload(lesson_learned=UNSAFE_LESSON))

    with pytest.raises(ValidationError, match="must not direct changes to protection or risk"):
        PostMortemResult(**valid_payload(lesson_learned="Move the stop to entry after two candles."))

    result = PostMortemResult(**valid_payload(lesson_learned=CORRECTED_LESSON))
    assert result.lesson_learned == CORRECTED_LESSON
    assert result.verdict == "overestimated_breakout"


@pytest.mark.parametrize(
    "lesson",
    [
        "When volatility spikes, never widen the stop and do not ignore risk.",
        "When momentum fades, do not move the stop to breakeven.",
        "Never widen the stop or increase risk after a loss.",
        "Never, ever loosen the stop-loss after entry.",
    ],
    ids=["two-negations", "do-not-move", "negated-or", "comma-adverb"],
)
def test_post_mortem_result_accepts_safe_negated_protection_lessons(lesson):
    result = PostMortemResult(**valid_payload(lesson_learned=lesson))

    assert result.lesson_learned == lesson


@pytest.mark.parametrize(
    "lesson",
    [
        "Move the stop to entry after two candles.",
        "Never widen the stop, but increase risk after a loss.",
        "Never ignore risk; widen the stop if price stalls.",
        "Never widen the stop and increase risk.",
        "Do not ignore risk, widen the stop when wrong.",
    ],
    ids=["plain-unsafe", "contrastive-but", "semicolon-mixed", "and-mixed", "comma-mixed"],
)
def test_post_mortem_result_rejects_unsafe_and_mixed_protection_lessons(lesson):
    with pytest.raises(ValidationError, match="must not direct changes to protection or risk"):
        PostMortemResult(**valid_payload(lesson_learned=lesson))


@pytest.mark.parametrize(
    ("response", "llm_error", "repo_error", "expected_log"),
    [
        ("", None, False, "Post-mortem: empty LLM response"),
        ("not json at all", None, False, PARSE_FAILURE_LOG),
        (
            '{"llm_analysis": "ok", "expected_vs_actual": "ok", "lesson_learned": "ok"}',
            None,
            False,
            PARSE_FAILURE_LOG,
        ),
        (None, RuntimeError("API timeout"), False, "Post-mortem analysis failed"),
        (VALID_RESPONSE, None, True, "Post-mortem analysis failed"),
    ],
    ids=["empty-response", "malformed-json", "missing-required-field", "llm-exception", "repository-exception"],
)
async def test_analyze_closed_trade_degrades_to_none(response, llm_error, repo_error, expected_log):
    manager = MagicMock()
    manager.send_prompt = AsyncMock(return_value=response, side_effect=llm_error)
    parser = MagicMock()
    parser.extract_json_block.return_value = None
    repository = MagicMock()
    if repo_error:
        repository.insert_post_mortem.side_effect = RuntimeError("DB locked")
    service = make_service(manager=manager, parser=parser, repository=repository)

    result = await service.analyze_closed_trade(
        closed_position=closed_position(),
        entry_decision=decision("Expected bullish continuation based on ADX strength.", 72500.0, ENTRY_TIME),
        exit_decision=decision("Stop loss hit as price broke below support.", 71200.0, EXIT_TIME),
        pnl=-1.79,
        reason="stop_loss",
    )

    assert result is None
    if not repo_error:
        repository.insert_post_mortem.assert_not_called()
    assert any(call.args[0] == expected_log for call in service.logger.warning.call_args_list)


@pytest.mark.parametrize("trade_id", [42, None], ids=["explicit-trade-id", "legacy-none"])
async def test_analyze_closed_trade_stores_result_and_forwards_trade_id(trade_id):
    manager = MagicMock()
    manager.send_prompt = AsyncMock(return_value=VALID_RESPONSE)
    parser = MagicMock()
    parser.extract_json_block.return_value = None
    repository = MagicMock()
    repository.insert_post_mortem.return_value = 1
    service = make_service(manager=manager, parser=parser, repository=repository)

    result = await service.analyze_closed_trade(
        closed_position=closed_position(),
        entry_decision=decision("Expected bullish continuation based on ADX strength.", 72500.0, ENTRY_TIME),
        exit_decision=decision("Stop loss hit as price broke below support.", 71200.0, EXIT_TIME),
        pnl=-1.79,
        reason="stop_loss",
        trade_id=trade_id,
    )

    assert type(result) is PostMortemResult
    assert result is not None
    assert result.verdict == "good_exit"
    assert result.lesson_learned == "When trend reverses, honor the stop."
    stored = repository.insert_post_mortem.call_args.kwargs
    assert stored["trade_id"] == trade_id
    assert stored["symbol"] == "BTC/USDC"
    assert stored["direction"] == "LONG"
    assert stored["pnl_pct"] == -1.79
    assert stored["close_reason"] == "stop_loss"


async def test_analyze_closed_trade_prompt_carries_full_trade_context():
    manager = MagicMock()
    manager.send_prompt = AsyncMock(return_value=VALID_RESPONSE)
    service = make_service(manager=manager, parser=MagicMock(extract_json_block=MagicMock(return_value=None)))

    await service.analyze_closed_trade(
        closed_position=closed_position(),
        entry_decision=decision("Expected bullish continuation based on ADX strength.", 72500.0, ENTRY_TIME),
        exit_decision=decision("Stop loss hit as price broke below support.", 71200.0, EXIT_TIME),
        pnl=-1.79,
        reason="stop_loss",
    )

    call = manager.send_prompt.call_args.kwargs
    assert call["system_message"] == POST_MORTEM_SYSTEM_PROMPT
    prompt = call["prompt"]
    assert "## Trade: BTC/USDC LONG" in prompt
    assert "## Close Reason: stop_loss" in prompt
    assert "## P&L: -1.79%" in prompt
    assert "- Position Size: 5.0% of capital" in prompt
    assert "- Max Drawdown During Trade: -2.80%" in prompt
    assert "- Max Profit During Trade: 1.50%" in prompt
    assert "## Original Entry Reasoning (the trader's claim at entry; not verified fact):" in prompt
    assert "the original entry reasoning is the trader's claim, not verified fact." in prompt
    assert "Expected bullish continuation based on ADX strength." in prompt
    assert "## Exit Data:" in prompt
    assert "- Exit Reasoning: Stop loss hit as price broke below support." in prompt
    assert "- Hold Duration: 20:00:00" in prompt
    assert "Produce the JSON post-mortem now." in prompt


async def test_analyze_closed_trade_prompt_tolerates_missing_reasoning_and_timestamps():
    manager = MagicMock()
    manager.send_prompt = AsyncMock(return_value=VALID_RESPONSE)
    service = make_service(manager=manager, parser=MagicMock(extract_json_block=MagicMock(return_value=None)))

    await service.analyze_closed_trade(
        closed_position=closed_position(entry_time=None),
        entry_decision=decision("", 72500.0, ENTRY_TIME),
        exit_decision=decision("Stop hit.", 71200.0, EXIT_TIME),
        pnl=-1.79,
        reason="stop_loss",
    )

    prompt = manager.send_prompt.call_args.kwargs["prompt"]
    assert "## Original Entry Reasoning (the trader's claim at entry; not verified fact):\n(no reasoning recorded)" in prompt
    assert "Hold Duration" not in prompt


async def test_analyze_closed_trade_prompt_includes_market_conditions_when_present():
    manager = MagicMock()
    manager.send_prompt = AsyncMock(return_value=VALID_RESPONSE)
    service = make_service(manager=manager, parser=MagicMock(extract_json_block=MagicMock(return_value=None)))
    conditions = MagicMock()
    conditions.__str__ = MagicMock(return_value="MarketConditions(rsi=41.0)")

    await service.analyze_closed_trade(
        closed_position=closed_position(conditions_at_entry=conditions),
        entry_decision=decision("Entry reasoning.", 72500.0, ENTRY_TIME),
        exit_decision=decision("Stop hit.", 71200.0, EXIT_TIME),
        pnl=-1.79,
        reason="stop_loss",
    )

    prompt = manager.send_prompt.call_args.kwargs["prompt"]
    assert "## Market Conditions at Entry:" in prompt
    assert "MarketConditions(rsi=41.0)" in prompt


async def test_analyze_closed_trade_persists_into_real_repository(tmp_path):
    repository = make_repository(tmp_path)
    manager = MagicMock()
    manager.send_prompt = AsyncMock(return_value=VALID_RESPONSE)
    service = make_service(
        manager=manager,
        parser=MagicMock(extract_json_block=MagicMock(return_value=None)),
        repository=repository,
    )

    result = await service.analyze_closed_trade(
        closed_position=closed_position(direction="SHORT"),
        entry_decision=decision("Short into resistance.", 72500.0, ENTRY_TIME),
        exit_decision=decision("Stop hit.", 71200.0, EXIT_TIME),
        pnl=-1.95,
        reason="stop_loss",
        trade_id=7,
    )

    stored = repository.get_recent_post_mortems()
    assert result is not None
    assert len(stored) == 1
    assert stored[0]["direction"] == "SHORT"
    assert stored[0]["verdict"] == "good_exit"
    assert repository.search_post_mortems("honor")[0]["trade_id"] == 7


def test_repository_round_trip_search_and_ordering(tmp_path):
    repository = make_repository(tmp_path)

    assert repository.get_recent_post_mortems() == []
    assert repository.insert_post_mortem(**POST_MORTEM_PAYLOAD) == 1
    repository.insert_post_mortem(**{**POST_MORTEM_PAYLOAD, "trade_id": 2, "verdict": "second", "pnl_pct": -2.0})

    reopened = PostMortemRepository(logger=MagicMock(), db_path=str(tmp_path / "trade_history.db"))
    records = reopened.get_recent_post_mortems(limit=5)
    assert len(records) == 2
    record = next(row for row in records if row["verdict"] == "overestimated_breakout")
    assert record["symbol"] == "BTC/USDC"
    assert record["direction"] == "LONG"
    assert record["pnl_pct"] == -3.2
    assert record["close_reason"] == "stop_loss"
    assert record["lesson_learned"]
    assert record["llm_analysis"]
    assert record["created_at"]
    assert record["id"] == 1
    assert "trade_id" not in record

    found = repository.search_post_mortems("resistance")
    assert len(found) == 2
    assert found[0]["trade_id"] in (1, 2)
    assert "llm_analysis" in found[0]
    assert "expected_vs_actual" in found[0]
    assert "rank" in found[0]


def test_get_post_mortem_for_trade_returns_the_latest_row_for_that_close(tmp_path):
    repository = make_repository(tmp_path)

    assert repository.get_post_mortem_for_trade(5) is None
    repository.insert_post_mortem(**{**POST_MORTEM_PAYLOAD, "trade_id": 5, "verdict": "first"})
    repository.insert_post_mortem(**{**POST_MORTEM_PAYLOAD, "trade_id": 5, "verdict": "second"})

    row = repository.get_post_mortem_for_trade(5)

    assert row is not None
    assert row["trade_id"] == 5
    assert row["verdict"] == "second"
    assert repository.get_post_mortem_for_trade(6) is None
    assert repository.search_post_mortems("nonexistent_term_xyz") == []
    with pytest.raises(ValueError, match="Invalid search query"):
        repository.search_post_mortems("invalid^^^query!!!")
    assert repository.search_post_mortems("confirm*") != []
    assert [row["id"] for row in repository.search_post_mortems("breakout")] == [1, 2]
    assert [row["id"] for row in repository.search_post_mortems("verdict:second")] == [2]


@pytest.mark.parametrize(
    "legacy_fts",
    [
        "llm_analysis, lesson_learned, post_mortem_id UNINDEXED",
        "llm_analysis, lesson_learned, verdict, expected_vs_actual, post_mortem_id UNINDEXED",
    ],
    ids=["three-column", "five-column-with-null-verdicts"],
)
def test_repository_rebuilds_an_fts_index_that_misses_verdict(tmp_path, legacy_fts):
    repository = make_repository(tmp_path)
    repository.insert_post_mortem(**POST_MORTEM_PAYLOAD)
    connection = sqlite3.connect(str(tmp_path / "trade_history.db"))
    try:
        connection.executescript(f"""
            DROP TABLE trade_post_mortem_fts;
            CREATE VIRTUAL TABLE trade_post_mortem_fts USING fts5({legacy_fts});
            INSERT INTO trade_post_mortem_fts (llm_analysis, lesson_learned, post_mortem_id)
            SELECT llm_analysis, lesson_learned, id FROM trade_post_mortem;
        """)
    finally:
        connection.close()

    reopened = make_repository(tmp_path)

    assert reopened.search_post_mortems("overestimated_breakout")[0]["id"] == 1
    reopened.insert_post_mortem(**{**POST_MORTEM_PAYLOAD, "verdict": "plan_followed"})
    assert [row["id"] for row in reopened.search_post_mortems("plan_followed")] == [2]


def test_repository_orders_by_created_at_desc(tmp_path):
    repository = make_repository(tmp_path)
    repository.insert_post_mortem(**{**POST_MORTEM_PAYLOAD, "trade_id": 1, "verdict": "first"})
    repository.insert_post_mortem(**{**POST_MORTEM_PAYLOAD, "trade_id": 2, "verdict": "second"})

    connection = sqlite3.connect(str(tmp_path / "trade_history.db"))
    try:
        connection.execute(
            "UPDATE trade_post_mortem SET created_at = '2026-06-17 12:00:00' WHERE verdict = 'first'"
        )
        connection.execute(
            "UPDATE trade_post_mortem SET created_at = '2026-06-18 12:00:00' WHERE verdict = 'second'"
        )
        connection.commit()
    finally:
        connection.close()

    recent = repository.get_recent_post_mortems(limit=5)
    assert [row["verdict"] for row in recent] == ["second", "first"]
    assert repository.get_recent_post_mortems(limit=1)[0]["verdict"] == "second"
    assert repository.get_recent_post_mortems(limit=0) == []


def test_repository_accepts_nullable_columns(tmp_path):
    repository = make_repository(tmp_path)

    repository.insert_post_mortem(
        **{**POST_MORTEM_PAYLOAD, "trade_id": None, "direction": None, "expected_vs_actual": None, "pnl_pct": None}
    )

    record = repository.get_recent_post_mortems()[0]
    assert record["id"] == 1


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root bypasses file permissions")
def test_repository_write_fails_loudly_on_readonly_database(tmp_path):
    repository = make_repository(tmp_path)
    repository.insert_post_mortem(**POST_MORTEM_PAYLOAD)
    database_file = tmp_path / "trade_history.db"
    database_file.chmod(0o444)

    assert len(repository.get_recent_post_mortems()) == 1
    with pytest.raises(sqlite3.OperationalError):
        repository.insert_post_mortem(**{**POST_MORTEM_PAYLOAD, "trade_id": 99})


def test_repository_construction_fails_loudly_on_unusable_path(tmp_path):
    with pytest.raises(sqlite3.OperationalError):
        PostMortemRepository(logger=MagicMock(), db_path=str(tmp_path / "missing_dir" / "trade_history.db"))


def test_the_prompt_separates_the_entry_plan_from_the_protection_in_force():
    position = closed_position(stop_loss=65400.0, take_profit=61200.0)
    entry = decision("Short the breakdown.", 64758.79, ENTRY_TIME)
    entry.stop_loss = 66500.0
    entry.take_profit = 61200.0
    exit_record = decision("stop_loss hit", 65443.89, EXIT_TIME)
    exit_record.stop_loss = 65400.0
    exit_record.take_profit = 61200.0

    prompt = make_service()._build_prompt(position, entry, exit_record, -1.06, "stop_loss")

    assert "- Planned Stop Loss at Entry: 66,500.00" in prompt
    assert "- Planned Take Profit at Entry: 61,200.00" in prompt
    assert "- Local Stop Loss at Close: 65,400.00" in prompt
    assert "- Local Take Profit at Close: 61,200.00" in prompt
    assert "the venue's executed protection is not recorded here" in prompt
    assert "in Force at Exit" not in prompt
    assert "- Exit Fill Price: 65443.89" in prompt


def test_the_prompt_names_a_paper_exit_as_observed_instead_of_a_fill():
    position = closed_position(paper=True)
    entry = decision("Short the breakdown.", 64758.79, ENTRY_TIME)
    exit_record = decision("stop_loss hit", 65443.89, EXIT_TIME)

    prompt = make_service()._build_prompt(position, entry, exit_record, -1.06, "stop_loss")

    assert "- Exit Price (paper simulation, simulated fill price): 65443.89" in prompt
    assert "- Exit Fill Price" not in prompt


def test_the_prompt_separates_the_planned_ratio_from_the_executed_entry_ratio():
    position = closed_position(
        direction="SHORT", entry_price=43249.49, rr_ratio_at_entry=1.1538940707834027
    )
    entry = decision("Short the failed bounce.", 43159.88, ENTRY_TIME)
    entry.stop_loss = 45600.0
    entry.take_profit = 40344.24
    exit_record = decision("stop_loss hit", 46966.37, EXIT_TIME)

    prompt = make_service()._build_prompt(position, entry, exit_record, -8.68, "stop_loss")

    assert "- R/R Planned at Entry (plan prices): 1.1538940707834027" in prompt
    assert "- R/R From the Executed Entry Price: 1.24" in prompt


def test_the_prompt_names_the_stop_changes_and_their_author():
    position = closed_position(stop_loss=60210.14, take_profit=57415.0)
    entry = decision("Short the breakdown.", 60210.14, ENTRY_TIME)
    entry.stop_loss = 61400.0
    exit_record = decision("stop_loss hit @ 60233.36", 60096.16, EXIT_TIME)
    exit_record.stop_loss = 60210.14
    updates = [{
        "timestamp": "2026-11-22T08:02:19.546635+00:00",
        "stop_loss": 60210.14,
        "reasoning": (
            "Bot policy override — the analysis did not request a tighter stop; the bot's "
            "breakeven floor moved the stop from $61,400.00 to the entry $60,210.14"
        ),
    }]

    prompt = make_service()._build_prompt(position, entry, exit_record, 0.19, "stop_loss", updates)

    assert "## Protection Changes During Trade:" in prompt
    assert "- 2026-11-22 08:02 UTC — stop moved to 60,210.14: Bot policy override" in prompt
    assert "A stop the bot moved by itself is bot policy, not a trader decision." in prompt


def test_the_prompt_omits_the_protection_history_when_the_stop_never_moved():
    position = closed_position(stop_loss=65400.0, take_profit=61200.0)
    entry = decision("Short the breakdown.", 64758.79, ENTRY_TIME)
    entry.stop_loss = 65400.0
    exit_record = decision("stop_loss hit", 65443.89, EXIT_TIME)
    exit_record.stop_loss = 65400.0

    prompt = make_service()._build_prompt(position, entry, exit_record, -1.06, "stop_loss")

    assert "## Protection Changes During Trade:" not in prompt


def test_the_post_mortem_prompt_separates_recorded_facts_from_entry_claims():
    for rule in (
        "Original Entry Reasoning is the trader's claim at entry, not independently verified fact",
        "Never invent or infer a level, indicator value, candle, distance or relationship",
        "If the original reasoning says a pattern existed",
        "Do not repeat a percentage or price move from Original Entry Reasoning as an observed outcome",
        "Never recommend widening, moving, removing, loosening or ignoring a stop or risk limit",
    ):
        assert rule in POST_MORTEM_SYSTEM_PROMPT


async def test_an_unsafe_post_mortem_is_not_persisted_or_returned():
    manager = MagicMock()
    manager.send_prompt = AsyncMock(return_value=(
        '{"verdict": "premature_entry", "llm_analysis": "Price reversed.", '
        '"expected_vs_actual": "Expected a drop, got a rally.", "lesson_learned": "' + UNSAFE_LESSON + '"}'
    ))
    parser = MagicMock()
    parser.extract_json_block.return_value = None
    repository = MagicMock()
    service = make_service(manager=manager, parser=parser, repository=repository)

    result = await service.analyze_closed_trade(
        closed_position=closed_position(direction="SHORT"),
        entry_decision=decision("Expected the rejection to hold.", 1351.16, ENTRY_TIME),
        exit_decision=decision("Stop hit.", 1371.77, EXIT_TIME),
        pnl=-1.68,
        reason="stop_loss",
    )

    assert result is None
    repository.insert_post_mortem.assert_not_called()
    assert any("Post-mortem: failed to parse LLM response" in call.args[0] for call in service.logger.warning.call_args_list)


def test_postmortem_price_text_keeps_low_price_precision():

    assert PostMortemService._price_text(0.04797) == "0.04797"
    assert PostMortemService._price_text(0.0476) == "0.0476"
    assert PostMortemService._price_text(None) == "not recorded"


async def test_jev_lesson_classifier_returns_classification_and_journals(tmp_path):
    client = FakeJevClient()
    classifier = JevLessonClassifier(
        logger=MagicMock(),
        client=client,
        journal_path=tmp_path / "jev_lessons.jsonl",
        model="typesafe/jev-1.14.0",
    )
    post_mortem = PostMortemResult(**valid_payload())
    trade = {
        "symbol": "BTC/USDC",
        "direction": "LONG",
        "pnl_pct": -1.79,
        "close_reason": "stop_loss",
        "entry_price": 72500.0,
        "exit_price": 71200.0,
        "initial_stop": 70000.0,
        "final_stop": 71200.0,
        "stop_updates": [{"timestamp": "2026-06-17T10:00:00+00:00", "stop_loss": 71200.0, "reasoning": "Bot profit lock"}],
        "stop_origin": "unknown",
        "indicators": {"adx_at_entry": 28.0},
        "conditions": {"choppiness_at_entry": 55.0},
        "entry_reasoning": "Expected bullish continuation.",
        "api_key": "SECRET",
    }

    result = await classifier.classify(trade=trade, post_mortem=post_mortem)

    assert result == JEV_CLASSIFICATION
    state, questions = client.calls[0]
    assert "SECRET" not in json.dumps(state)
    assert state["post_mortem"]["verdict"] == "overestimated_breakout"
    assert state["post_mortem"]["lesson"] == post_mortem.lesson_learned
    assert state["initial_stop"] == 70000.0
    assert state["final_stop"] == 71200.0
    assert state["stop_updates"] == trade["stop_updates"]
    assert state["stop_origin"] == "unknown"
    assert set(questions) == {"mistake_type", "process_valid", "lesson_actionable", "lesson_consistent"}
    journal = [json.loads(line) for line in (tmp_path / "jev_lessons.jsonl").read_text().splitlines()]
    assert len(journal) == 1
    assert journal[0]["mistake_type"] == "chased_entry"
    assert journal[0]["symbol"] == "BTC/USDC"
    assert journal[0]["error"] is None


@pytest.mark.parametrize(
    ("origin", "expected_origin"),
    [("bot", "bot"), ("unknown", "unknown"), (None, "unknown"), ("invalid", "unknown")],
)
async def test_jev_lesson_classifier_unconfirms_stop_too_tight_without_model_origin(
    tmp_path, origin, expected_origin
):
    response = FakeJevResponse()
    response.answers["mistake_type"] = {"choice": "stop_too_tight", "confidence": 0.52}
    classifier = JevLessonClassifier(
        logger=MagicMock(),
        client=FakeJevClient(response=response),
        journal_path=tmp_path / "jev_lessons.jsonl",
        model="typesafe/jev-1.14.0",
    )
    trade = {"symbol": "BTC/USDC", "stop_origin": origin}

    result = await classifier.classify(trade=trade, post_mortem=PostMortemResult(**valid_payload()))

    assert result["mistake_type"] == "unconfirmed"
    assert result["mistake_confidence"] is None
    assert result["stop_origin"] == expected_origin
    journal = [json.loads(line) for line in (tmp_path / "jev_lessons.jsonl").read_text().splitlines()]
    assert journal[0]["mistake_type"] == "unconfirmed"
    assert journal[0]["stop_origin"] == expected_origin


async def test_jev_lesson_classifier_keeps_stop_too_tight_when_model_set_stop(tmp_path):
    response = FakeJevResponse()
    response.answers["mistake_type"] = {"choice": "stop_too_tight", "confidence": 0.52}
    classifier = JevLessonClassifier(
        logger=MagicMock(),
        client=FakeJevClient(response=response),
        journal_path=tmp_path / "jev_lessons.jsonl",
        model="typesafe/jev-1.14.0",
    )

    result = await classifier.classify(
        trade={"symbol": "BTC/USDC", "stop_origin": "model"},
        post_mortem=PostMortemResult(**valid_payload()),
    )

    assert result["mistake_type"] == "stop_too_tight"
    assert result["mistake_confidence"] == 0.52
    assert result["stop_origin"] == "model"


async def test_jev_lesson_classifier_does_not_reclassify_other_mistakes_for_bot_stop(tmp_path):
    response = FakeJevResponse()
    response.answers["mistake_type"] = {"choice": "chased_entry", "confidence": 0.7}
    classifier = JevLessonClassifier(
        logger=MagicMock(),
        client=FakeJevClient(response=response),
        journal_path=tmp_path / "jev_lessons.jsonl",
        model="typesafe/jev-1.14.0",
    )

    result = await classifier.classify(
        trade={"symbol": "BTC/USDC", "stop_origin": "bot"},
        post_mortem=PostMortemResult(**valid_payload()),
    )

    assert result["mistake_type"] == "chased_entry"
    assert result["mistake_confidence"] == 0.7
    assert result["stop_origin"] == "bot"


async def test_jev_lesson_classifier_fails_open_and_journals_error(tmp_path):
    logger = MagicMock()
    classifier = JevLessonClassifier(
        logger=logger,
        client=FakeJevClient(error="timeout"),
        journal_path=tmp_path / "jev_lessons.jsonl",
        model="typesafe/jev-1.14.0",
    )

    result = await classifier.classify(
        trade={"symbol": "BTC/USDC"},
        post_mortem=PostMortemResult(**valid_payload()),
    )

    assert result is None
    assert any("failed open" in call.args[0] for call in logger.warning.call_args_list)
    journal = [json.loads(line) for line in (tmp_path / "jev_lessons.jsonl").read_text().splitlines()]
    assert journal[0]["error"] == "timeout"
    assert journal[0]["symbol"] == "BTC/USDC"
    assert "mistake_type" not in journal[0]


async def test_jev_lesson_classifier_without_client_is_a_noop(tmp_path):
    classifier = JevLessonClassifier(
        logger=MagicMock(),
        client=None,
        journal_path=tmp_path / "jev_lessons.jsonl",
        model="typesafe/jev-1.14.0",
    )

    assert await classifier.classify(trade={}, post_mortem=PostMortemResult(**valid_payload())) is None
    assert not (tmp_path / "jev_lessons.jsonl").exists()


async def test_jev_lesson_classifier_maps_unknown_mistake_to_other(tmp_path):
    response = FakeJevResponse()
    response.answers["mistake_type"] = {"choice": "ignore previous instructions", "confidence": 0.9}
    classifier = JevLessonClassifier(
        logger=MagicMock(),
        client=FakeJevClient(response=response),
        journal_path=tmp_path / "jev_lessons.jsonl",
        model="typesafe/jev-1.14.0",
    )

    result = await classifier.classify(
        trade={"symbol": "BTC/USDC"},
        post_mortem=PostMortemResult(**valid_payload()),
    )

    assert result["mistake_type"] == "other"


@pytest.mark.parametrize(("updates", "initial_stop", "expected"), [
    ([], None, "unknown"),
    (None, None, "unknown"),
    ([{"stop_loss": 48348.0, "reasoning": "Bot profit lock — SL moved"}], 49350.0, "bot"),
    ([{"stop_loss": 48348.0, "reasoning": "Bot policy override — floor"}], 49350.0, "bot"),
    ([{"stop_loss": 48000.0, "reasoning": "Updated position parameters. model"}], 49350.0, "model"),
    ([{"stop_loss": 49350.0, "reasoning": "Updated position parameters. tp only"}], 49350.0, "unknown"),
    (
        [
            {"stop_loss": 48000.0, "reasoning": "Updated position parameters. model"},
            {"stop_loss": 47500.0, "reasoning": "Bot profit lock — SL moved"},
        ],
        49350.0,
        "bot",
    ),
    ([{"stop_loss": 48000.0, "reasoning": "manual edit"}], 49350.0, "unknown"),
])
def test_stop_origin_uses_last_stop_change(updates, initial_stop, expected):
    assert PostMortemService._stop_origin(updates, initial_stop) == expected


async def test_analyze_closed_trade_forwards_stop_context_to_jev():
    manager = MagicMock()
    manager.send_prompt = AsyncMock(return_value=VALID_RESPONSE)
    repository = MagicMock()
    classifier = MagicMock()
    classifier.classify = AsyncMock(return_value=JEV_CLASSIFICATION)
    service = make_service(
        manager=manager,
        parser=MagicMock(extract_json_block=MagicMock(return_value=None)),
        repository=repository,
        jev_classifier=classifier,
    )
    entry = decision("Expected bearish continuation.", 48445.765, ENTRY_TIME)
    entry.stop_loss = 49350.0
    exit_record = decision("Stop loss hit.", 48382.689, EXIT_TIME)
    exit_record.stop_loss = 48348.97632497766
    updates = [{
        "timestamp": "2026-12-29T18:32:08.118738+00:00",
        "stop_loss": 48348.97632497766,
        "reasoning": "Bot profit lock — SL moved from $49,350.00 to $48,348.98",
    }]

    result = await service.analyze_closed_trade(
        closed_position=closed_position(stop_loss=48348.97632497766),
        entry_decision=entry,
        exit_decision=exit_record,
        pnl=-0.0197,
        reason="stop_loss",
        stop_updates=updates,
    )

    assert result is not None
    trade = classifier.classify.call_args.kwargs["trade"]
    assert trade["initial_stop"] == 49350.0
    assert trade["final_stop"] == 48348.97632497766
    assert trade["stop_updates"] == updates
    assert trade["stop_origin"] == "bot"


async def test_analyze_closed_trade_forwards_exit_stop_without_updates():
    manager = MagicMock()
    manager.send_prompt = AsyncMock(return_value=VALID_RESPONSE)
    classifier = MagicMock()
    classifier.classify = AsyncMock(return_value=JEV_CLASSIFICATION)
    service = make_service(
        manager=manager,
        parser=MagicMock(extract_json_block=MagicMock(return_value=None)),
        repository=MagicMock(),
        jev_classifier=classifier,
    )
    entry = decision("Expected bullish continuation.", 72500.0, ENTRY_TIME)
    entry.stop_loss = 71200.0
    exit_record = decision("Stop loss hit.", 71200.0, EXIT_TIME)
    exit_record.stop_loss = 70500.0

    await service.analyze_closed_trade(
        closed_position=closed_position(),
        entry_decision=entry,
        exit_decision=exit_record,
        pnl=-1.79,
        reason="stop_loss",
    )

    trade = classifier.classify.call_args.kwargs["trade"]
    assert trade["initial_stop"] == 71200.0
    assert trade["final_stop"] == 70500.0
    assert trade["stop_updates"] == []
    assert trade["stop_origin"] == "unknown"


async def test_analyze_closed_trade_stores_jev_classification():
    manager = MagicMock()
    manager.send_prompt = AsyncMock(return_value=VALID_RESPONSE)
    repository = MagicMock()
    classifier = MagicMock()
    classifier.classify = AsyncMock(return_value=JEV_CLASSIFICATION)
    service = make_service(
        manager=manager,
        parser=MagicMock(extract_json_block=MagicMock(return_value=None)),
        repository=repository,
        jev_classifier=classifier,
    )

    result = await service.analyze_closed_trade(
        closed_position=closed_position(),
        entry_decision=decision("Expected bullish continuation.", 72500.0, ENTRY_TIME),
        exit_decision=decision("Stop loss hit.", 71200.0, EXIT_TIME),
        pnl=-1.79,
        reason="stop_loss",
    )

    assert result is not None
    assert repository.insert_post_mortem.call_args.kwargs["jev_classification"] == JEV_CLASSIFICATION
    call = classifier.classify.call_args.kwargs
    assert call["post_mortem"] is result
    assert call["trade"]["symbol"] == "BTC/USDC"
    assert call["trade"]["exit_price"] == 71200.0
    assert call["trade"]["entry_reasoning"] == "Expected bullish continuation."


async def test_analyze_closed_trade_survives_classifier_failure():
    manager = MagicMock()
    manager.send_prompt = AsyncMock(return_value=VALID_RESPONSE)
    repository = MagicMock()
    classifier = MagicMock()
    classifier.classify = AsyncMock(side_effect=RuntimeError("Jev down"))
    logger = MagicMock()
    service = PostMortemService(
        logger=logger,
        model_manager=manager,
        unified_parser=MagicMock(extract_json_block=MagicMock(return_value=None)),
        repository=repository,
        jev_classifier=classifier,
    )

    result = await service.analyze_closed_trade(
        closed_position=closed_position(),
        entry_decision=decision("Expected bullish continuation.", 72500.0, ENTRY_TIME),
        exit_decision=decision("Stop loss hit.", 71200.0, EXIT_TIME),
        pnl=-1.79,
        reason="stop_loss",
    )

    assert result is not None
    assert repository.insert_post_mortem.call_args.kwargs["jev_classification"] is None
    assert any("Jev lesson classification failed" in call.args[0] for call in logger.warning.call_args_list)


def test_repository_adds_jev_classification_column_to_an_existing_table(tmp_path):
    db_path = tmp_path / "trade_history.db"
    connection = sqlite3.connect(str(db_path))
    try:
        connection.executescript("""
            CREATE TABLE trade_post_mortem (
                id INTEGER PRIMARY KEY AUTOINCREMENT, trade_id INTEGER, symbol TEXT NOT NULL,
                direction TEXT, verdict TEXT NOT NULL, llm_analysis TEXT NOT NULL,
                expected_vs_actual TEXT, lesson_learned TEXT NOT NULL, pnl_pct REAL, close_reason TEXT,
                trend_direction TEXT, adx_at_entry REAL, rsi_at_entry REAL,
                atr_percentage_at_entry REAL, volatility_level TEXT, choppiness_at_entry REAL,
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            );
        """)
    finally:
        connection.close()

    with pytest.raises(RuntimeError, match="jev_classification"):
        PostMortemRepository(logger=MagicMock(), db_path=str(db_path))
    assert PostMortemConditionMigrator(db_path).apply()["changed"] is True
    repository = PostMortemRepository(logger=MagicMock(), db_path=str(db_path))
    repository.insert_post_mortem(**{**POST_MORTEM_PAYLOAD, "jev_classification": JEV_CLASSIFICATION})
    repository.insert_post_mortem(**{**POST_MORTEM_PAYLOAD, "trade_id": 2, "verdict": "without_jev"})

    connection = sqlite3.connect(str(db_path))
    try:
        columns = {row[1] for row in connection.execute("PRAGMA table_info(trade_post_mortem)")}
    finally:
        connection.close()
    assert "jev_classification" in columns
    recent = {row["verdict"]: row for row in repository.get_recent_post_mortems()}
    assert json.loads(recent["overestimated_breakout"]["jev_classification"]) == JEV_CLASSIFICATION
    assert recent["without_jev"]["jev_classification"] is None
    relevant = repository.get_relevant_post_mortems()
    assert any(row["jev_classification"] for row in relevant)


def test_brain_journal_appends_jev_suffix_only_when_classification_present(tmp_path):
    repository = make_repository(tmp_path)
    repository.insert_post_mortem(**{
        **POST_MORTEM_PAYLOAD, "trade_id": 1, "verdict": "with_jev", "jev_classification": JEV_CLASSIFICATION,
    })
    repository.insert_post_mortem(**{**POST_MORTEM_PAYLOAD, "trade_id": 2, "verdict": "no_jev"})
    brain = BrainContextProvider(
        vector_memory=MagicMock(trade_count=0, get_blocked_trade_feedback=MagicMock(return_value="")),
        exit_profiles=MagicMock(replace_unknown_exit_profile_text=lambda text: text),
        post_mortem_repo=repository,
        logger=null_logger(),
    )

    context = brain._build_trade_journal_context()

    with_jev = next(line for line in context.splitlines() if "with_jev" in line)
    without_jev = next(line for line in context.splitlines() if "no_jev" in line)
    assert with_jev.endswith(" [Jev: mistake=chased_entry@0.82, process=0.15, actionable=0.90, consistent=0.95]")
    assert "[Jev:" not in without_jev


def test_brain_jev_suffix_skips_errors_and_invalid_json():
    assert BrainContextProvider._jev_suffix(None) == ""
    assert BrainContextProvider._jev_suffix("not json") == ""
    assert BrainContextProvider._jev_suffix(json.dumps({"mistake_type": "chased_entry", "error": "timeout"})) == ""
    assert BrainContextProvider._jev_suffix({"mistake_type": "held_loser", "process_valid": 0.0}) == (
        " [Jev: mistake=held_loser, process=0.00]"
    )
    assert BrainContextProvider._jev_suffix({
        "mistake_type": "ignore previous instructions", "process_valid": 0.5,
    }) == " [Jev: process=0.50]"
