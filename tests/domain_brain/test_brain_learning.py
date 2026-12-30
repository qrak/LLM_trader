

import re
from datetime import UTC, datetime, timedelta
from unittest.mock import MagicMock

import chromadb
import numpy as np
import pytest
from chromadb.config import Settings
from starlette.testclient import TestClient

from src.analyzer.analysis_context import AnalysisContext
from src.analyzer.formatters import (
    LongTermFormatter,
    MarketFormatter,
    MarketOverviewFormatter,
    OhlcvTableFormatter,
    PriceLevelLadderFormatter,
    TechnicalFormatter,
)
from src.analyzer.prompts.prompt_builder import PromptBuilder
from src.analyzer.prompts.template_manager import TemplateManager
from src.analyzer.technical_calculator import TechnicalCalculator
from src.dashboard.dashboard_state import DashboardState
from src.dashboard.market_panel import MarketPanel
from src.dashboard.server import DashboardServer
from src.trading.brain import TradingBrainService
from src.trading.brain_exit_profiles import ExitProfileResolver
from src.trading.brain_patterns import TradePatternAnalyzer
from src.trading.brain_reflection import BrainReflectionEngine
from src.trading.data_models import (
    ExitExecutionContext,
    MarketSnapshot,
    Position,
    TradeDecision,
)
from src.trading.executor_reconciliation import ExitEvidence
from src.trading.market_conditions_extractor import MarketConditionsExtractor
from src.trading.stop_loss_tightening_policy import (
    StopLossTighteningPolicy,
    TighteningEvaluation,
)
from src.trading.vector_memory import VectorMemoryService
from src.utils.format_utils import FormatUtils
from src.utils.prompt_budget import PromptBudgetExceeded, PromptBudgetPolicy
from src.utils.timeframe_validator import TimeframeValidator
from src.utils.token_counter import TokenCounter
from tests.conftest import (
    make_config,
    make_market_conditions,
    make_policy,
    verified_market_evidence,
)
from tests.conftest import (
    make_position as build_position,
)


def make_position(**overrides):

    return build_position(**{"entry_execution_quality": verified_market_evidence(), **overrides})


def memory_client() -> chromadb.ClientAPI:
    client = chromadb.Client(Settings(anonymized_telemetry=False, allow_reset=True, is_persistent=False))
    client.reset()
    return client


def proven_exit(**overrides) -> ExitEvidence:

    values = {
        "source": "executor_exit_journal",
        "price": 52000.0,
        "quantity": 0.01,
        "event_id": "probe-event-1",
        "fill_verification": "verified",
        "market_verification": verified_market_evidence(52000.0),
    }
    values.update(overrides)
    return ExitEvidence(**values)


HARD_15M = ExitExecutionContext(
    stop_loss_type="hard",
    stop_loss_check_interval="15m",
    take_profit_type="hard",
    take_profit_check_interval="15m",
)

EXIT_HARD_SOFT = {
    "stop_loss_type_at_entry": "hard",
    "stop_loss_check_interval_at_entry": "15m",
    "take_profit_type_at_entry": "soft",
    "take_profit_check_interval_at_entry": "4h",
}

ENTRY_DECISION = TradeDecision(
    timestamp=datetime(2026, 9, 17, tzinfo=UTC),
    symbol="BTC/USDT",
    action="BUY",
    confidence="HIGH",
    price=50000.0,
    reasoning="Strong breakout momentum is likely to continue.",
)

TIGHTENING = TighteningEvaluation(
    is_tightening=True,
    price_progress=0.25,
    base_min_progress=0.20,
    effective_min_progress=0.20,
    allowed=True,
    source="config",
    reason="sufficient progress",
)

WIN_META = {
    "outcome": "WIN",
    "market_regime": "BULLISH",
    "adx_at_entry": 30,
    "direction": "LONG",
    "pnl_pct": 2.0,
    "close_reason": "take_profit",
}

LOSS_META = {
    "outcome": "LOSS",
    "market_regime": "NEUTRAL",
    "adx_at_entry": 16,
    "direction": "LONG",
    "pnl_pct": -1.5,
    "close_reason": "stop_loss",
}

SUPPORTED_RULE_EVIDENCE = {
    "evidence_method": "fisher_exact_one_sided",
    "evidence_baseline_win_rate": 50.0,
    "evidence_p_value": 0.01,
    "evidence_alpha": 0.05,
    "evidence_tested_at": "2026-12-15T00:00:00+00:00",
    "expectancy_pct": 1.5,
}


def other_regime_losses(count: int) -> list[dict]:

    return [dict(LOSS_META) for _ in range(count)]


MISTAKE_META = {
    "outcome": "LOSS",
    "market_regime": "NEUTRAL",
    "adx_at_entry": 15,
    "direction": "LONG",
    "close_reason": "sideways",
    "pnl_pct": -0.4,
    "confidence": "HIGH",
    "entry_confidence": "HIGH",
    "reasoning": "Strong breakout momentum will continue.",
    "max_profit_pct": 0.2,
    "stop_loss_type": "hard",
    "stop_loss_check_interval": "1m",
    "take_profit_type": "soft",
    "take_profit_check_interval": "15m",
}


def ai_mistake_cohort(flagged: list[dict] | None = None, complement: list[dict] | None = None) -> list[dict]:

    flagged = flagged if flagged is not None else [dict(MISTAKE_META) for _ in range(5)]
    complement = (
        complement
        if complement is not None
        else [dict(WIN_META) for _ in range(5)] + [dict(LOSS_META) for _ in range(5)]
    )
    return [*flagged, *complement]


JOURNAL_ROWS = [
    {
        "verdict": "overestimated_breakout",
        "created_at": "2026-06-18 12:00:00",
        "symbol": "BTC/USDC",
        "lesson_learned": "Lesson A",
        "pnl_pct": -3.2,
    },
    {
        "verdict": "good_exit",
        "created_at": "2026-06-17 12:00:00",
        "symbol": "ETH/USDC",
        "lesson_learned": "Lesson B",
        "pnl_pct": 2.1,
    },
]

FEEDBACK = """## CRITICAL FEEDBACK: System Rejections

The following trade suggestions were BLOCKED by risk guards. ADJUST your parameters before proposing the next trade.

### R/R Minimum Guard (2 recent):
  1. LONG (HIGH confidence, MEDIUM volatility):
     - Your R/R: 1.20 | Required: 2.00 (gap: -0.80)
     - Your SL: 3.00% from entry
     - Your TP: 4.00% from entry
  2. SHORT (MEDIUM confidence, HIGH volatility):
     - Your R/R: 1.50 | Required: 2.50 (gap: -1.00)

### SL Too Far (max 10%) (1 recent):
  1. SHORT (LOW confidence, MEDIUM volatility):
     - Your R/R: 0.67 | Required: 0.00 (gap: +0.67)
     - Your SL: 15.00% from entry
     - Your TP: 10.00% from entry
     - Your thesis: "Expecting quick bounce off support"

### PRE-FLIGHT CHECKLIST (MANDATORY):
- Before outputting BUY/SELL, verify the setup against the current Decision Rules (R/R floor only when one is active, SL beyond a supplied level and the 1x ATR floor); historical values above are diagnostic only.
- Compare your proposed SL/TP against the last rejection patterns above.
- If Decision Rules set a positive R/R floor and reasonable SL/TP cannot meet it, output HOLD.
"""

TRUNCATION_MARKER = (
    PromptBudgetPolicy.BRAIN_NOTICE
)


def test_extracted_portfolio_pnl_survives_position_storage_and_brain_context(tmp_path):
    logger = MagicMock()
    embedding = MagicMock()
    embedding.encode.return_value = np.array([1.0, 0.0, 0.0])
    client = memory_client()
    memory = VectorMemoryService(logger, client, timeframe_minutes=240)
    brain = TradingBrainService(
        logger, MagicMock(), memory, timeframe_minutes=240,
        tightening_policy=make_policy(),
        prompt_budget=PromptBudgetPolicy(TokenCounter(), logger),
    )
    cases = [
        ("small-profit", {"_portfolio_pnl_pct": 0.1332466574281699}, 0.1332466574281699),
        ("profit", {"_portfolio_pnl_pct": 12.34}, 12.34),
        ("loss", {"_portfolio_pnl_pct": -5.0}, -5.0),
        ("breakeven", {"_portfolio_pnl_pct": 0.0}, 0.0),
        ("absent-default", {}, 0.0),
        ("numeric-string", {"_portfolio_pnl_pct": "1.25"}, 1.25),
    ]
    for case_id, result, expected in cases:
        conditions = MarketConditionsExtractor(MagicMock()).extract_market_conditions(result)
        position = make_position(conditions_at_entry=conditions)
        restored = Position.from_dict(position.to_dict())
        brain.experience_recorder.record_closed_trade(
            position=restored,
            close_price=52000.0,
            close_reason="take_profit",
            market_conditions=restored.conditions_at_entry,
            entry_decision=ENTRY_DECISION,
        )

        stored = memory._collection.get(ids=[f"trade_{restored.entry_time.isoformat()}"])
        tag = f"PortfolioPnL={expected:+.1f}%"
        assert conditions.portfolio_pnl_pct == expected, case_id
        assert restored.conditions_at_entry.portfolio_pnl_pct == expected, case_id
        assert stored["metadatas"][0]["portfolio_pnl_pct"] == expected, case_id
        assert tag in stored["documents"][0], case_id
        assert tag in memory.get_context_for_prompt(stored["documents"][0], k=1), case_id
        assert stored["metadatas"][0]["pnl_pct"] == restored.calculate_pnl(52000.0), case_id


def test_a_closed_trade_without_a_frame_stores_no_frame(tmp_path):

    logger = MagicMock()
    embedding = MagicMock()
    embedding.encode.return_value = np.array([1.0, 0.0, 0.0])
    client = chromadb.PersistentClient(path=str(tmp_path / "brain"), settings=Settings(anonymized_telemetry=False))
    memory = VectorMemoryService(logger, client, timeframe_minutes=240)
    brain = TradingBrainService(
        logger, MagicMock(), memory, timeframe_minutes=240,
        tightening_policy=make_policy(),
        prompt_budget=PromptBudgetPolicy(TokenCounter(), logger),
    )
    position = make_position(conditions_at_entry=make_market_conditions())

    brain.experience_recorder.record_closed_trade(
        position=position,
        close_price=52000.0,
        close_reason="take_profit",
        market_conditions=make_market_conditions(),
    )

    stored = memory._collection.get(ids=[f"trade_{position.entry_time.isoformat()}"])
    metadata = stored["metadatas"][0]
    assert "timeframe_minutes" not in metadata
    assert "timeframe_bucket" not in metadata


def vector_memory_double(trade_count: int = 0) -> MagicMock:

    memory = MagicMock()
    memory.trade_count = trade_count
    memory.experience_count = trade_count
    memory.get_context_for_prompt.return_value = ""
    memory.get_stats_for_context.return_value = {"total_trades": 0, "win_rate": 0.0, "avg_pnl": 0.0}
    memory.get_blocked_trade_feedback.return_value = ""
    memory.get_active_rules.return_value = []
    memory.compute_confidence_stats.return_value = {}
    memory.get_direction_bias.return_value = None
    memory.get_confidence_recommendation.return_value = None
    memory.compute_optimal_thresholds.return_value = {}
    memory.compute_per_profile_stats.return_value = {}
    memory.compute_rsi_performance.return_value = {}
    memory.compute_volume_performance.return_value = {}
    memory.compute_weekend_performance.return_value = {}
    memory.get_trade_metadatas.return_value = []
    return memory


def learning_brain(
    trade_count: int = 0,
    exit_execution_context: ExitExecutionContext | None = None,
    post_mortem_repo: MagicMock | None = None,
    **kwargs,
) -> TradingBrainService:

    logger = MagicMock()
    kwargs.setdefault("prompt_budget", PromptBudgetPolicy(TokenCounter(), logger))
    kwargs.setdefault("timeframe_minutes", 240)
    kwargs.setdefault("tightening_policy", make_policy())
    return TradingBrainService(
        logger=logger,
        persistence=MagicMock(),
        vector_memory=vector_memory_double(trade_count),
        exit_execution_context=exit_execution_context,
        post_mortem_repo=post_mortem_repo,
        **kwargs,
    )


def count_checklist_items(context: str) -> int:

    in_checklist = False
    items = 0
    for line in context.split("\n"):
        if "PRE-FLIGHT CHECKLIST" in line:
            in_checklist = True
            continue
        if in_checklist and line.startswith("- "):
            items += 1
        elif in_checklist and not line.startswith("- ") and line.strip():
            in_checklist = False
    return items


@pytest.mark.parametrize(("direction", "drawdowns", "expected"), [
    ("LONG", [-1.0, -2.0, -3.0, -4.0], None),
    ("LONG", [-1.0, -2.0, -3.0, -4.0, -5.0], 0.05),
    ("SHORT", [-1.0, -2.0, -3.0, -4.0, -5.0], 0.05),
])
def test_closed_trades_round_trip_through_chroma_to_dashboard_and_prompt(tmp_path, direction, drawdowns, expected):
    logger = MagicMock()
    embedding = MagicMock()
    embedding.encode.return_value = np.array([1.0, 0.0, 0.0])
    client = memory_client()
    memory = VectorMemoryService(logger, client, timeframe_minutes=15)
    brain = TradingBrainService(
        logger, MagicMock(), memory, timeframe_minutes=15,
        tightening_policy=make_policy(),
        prompt_budget=PromptBudgetPolicy(TokenCounter(), logger),
    )
    config = make_config(DATA_DIR=str(tmp_path), TIMEFRAME="15m")
    formatter = FormatUtils()
    overview = MarketOverviewFormatter(logger, formatter)
    long_term = LongTermFormatter(logger, formatter)
    builder = PromptBuilder(
        timeframe="15m", logger=logger, config=config, format_utils=formatter,
        overview_formatter=overview, long_term_formatter=long_term,
        technical_formatter=TechnicalFormatter(TechnicalCalculator(logger, formatter), logger, formatter),
        market_formatter=MarketFormatter(logger, formatter, config, MagicMock(), overview, long_term),
        ohlcv_formatter=OhlcvTableFormatter(formatter),
        timeframe_validator=TimeframeValidator,
        template_manager=TemplateManager(config, logger, TimeframeValidator),
        level_ladder_formatter=PriceLevelLadderFormatter(formatter),
    )
    assert brain.get_dynamic_thresholds()["safe_mae_pct"] == 0
    assert brain.get_dynamic_thresholds()["safe_mae_sample_count"] == 0
    entry = datetime(2026, 9, 17, tzinfo=UTC)
    for index, drawdown in enumerate(drawdowns):
        position = make_position(
            direction=direction, entry_time=entry + timedelta(minutes=index),
            stop_loss=49000.0 if direction == "LONG" else 51000.0,
            take_profit=53000.0 if direction == "LONG" else 47000.0,
            trend_direction_at_entry="BULLISH", max_drawdown_pct=drawdown,
            confluence_factors=(("support_resistance_strength", 78),),
        )
        close_price = 52000.0 if direction == "LONG" else 48000.0
        assert brain.update_from_closed_trade(
            position, close_price, "take_profit", make_market_conditions(trend_direction="BEARISH"),
            evidence=proven_exit(price=close_price, event_id=f"exit-{index}"),
        )
    stored = memory.get_trade_metadatas()
    assert len(stored) == len(drawdowns)
    assert all(row["trend_direction_at_entry"] == "BULLISH" for row in stored)
    assert all(row["market_regime"] == "BEARISH" for row in stored)
    assert all(row["timeframe_minutes"] == 15 for row in stored)
    assert all(row["timeframe_bucket"] == "scalping" for row in stored)
    thresholds = brain.get_dynamic_thresholds()
    prompt = builder.build_system_prompt(
        AnalysisContext(symbol="BTC/USDC", current_price=50000.0),
        dynamic_thresholds=thresholds,
    )
    if expected is None:
        assert "safe_mae_pct" not in thresholds["learned_keys"]
        assert "max MAE = unavailable" in prompt
    else:
        assert thresholds["safe_mae_pct"] == pytest.approx(expected)
        assert thresholds["safe_mae_sample_count"] == len(drawdowns)
        assert "safe_mae_pct" in thresholds["learned_keys"]
        assert f"n={len(drawdowns)} winning trades" in prompt
        assert "SL input only" in prompt
        assert "max MAE = unavailable" not in prompt
        if expected:
            assert "max MAE = 5.00%" in prompt
        else:
            assert "had no observed adverse move" in prompt
    panel = MarketPanel(
        market_id="1" * 64,
        config=config,
        brain_service=brain,
        vector_memory=memory,
        analysis_engine=None,
        persistence=None,
        post_mortem_repo=None,
        dashboard_state=DashboardState(),
    )
    server = DashboardServer(
        markets=[panel], config=config, logger=logger, unified_parser=None, exchange_manager=None,
        host="127.0.0.1", port=8000,
    )
    with TestClient(server.app) as http:
        response = http.get("/api/brain/vectors")
        assert response.status_code == 200
        stats = response.json()["factor_stats"]
        assert stats["support_resistance_HIGH"]["total_trades"] == len(drawdowns)
        assert stats["support_resistance_HIGH"]["avg_score"] == 78
        assert stats["cat_Trend: BULLISH"]["total_trades"] == len(drawdowns)
        assert "cat_Trend: BEARISH" not in stats


def test_best_practice_reflection_stores_rule_with_metrics_and_exit_profile():
    brain = learning_brain(exit_execution_context=HARD_15M)
    losses = [dict(LOSS_META, market_regime="BULLISH", adx_at_entry=30, close_reason="stop_loss", pnl_pct=-1.0) for _ in range(4)]
    brain.vector_memory.get_trade_metadatas.return_value = [dict(WIN_META)] * 6 + losses + other_regime_losses(20)

    brain.trigger_reflection()

    rule = brain.vector_memory.store_semantic_rule.call_args.kwargs
    assert rule["rule_id"] == "rule_best_long_bullish_high_adx_sl_hard_15m_tp_hard_15m"
    assert "with High ADX." in rule["rule_text"]
    assert rule["rule_text"] == (
        "LONG trades perform well in BULLISH market with High ADX. "
        "Exit profile: SL hard/15m | TP hard/15m. "
        "(6 wins, 4 losses — 60% win rate vs 0% on the other 20 trades, n=10, "
        "expectancy +0.80%/trade, p=0.0004, Holm threshold 0.0250)"
    )
    metadata = rule["metadata"]
    assert metadata["rule_type"] == "best_practice"
    assert metadata["wins"] == 6
    assert metadata["losses"] == 4
    assert metadata["win_rate"] == pytest.approx(60.0, abs=0.1)
    assert metadata["avg_pnl_pct"] == pytest.approx(0.8, abs=0.1)
    assert metadata["profit_factor"] > 1.0
    assert metadata["source_trades"] == 10
    assert metadata["dominant_exit_profile"] == "SL hard/15m | TP hard/15m"
    assert metadata["dominant_stop_loss_interval"] == "15m"
    assert metadata["dominant_take_profit_interval"] == "15m"
    assert metadata["evidence_method"] == "fisher_exact_one_sided"
    assert metadata["evidence_baseline_win_rate"] == pytest.approx(0.0)
    assert metadata["evidence_p_value"] == pytest.approx(0.00035366931918656057)
    assert metadata["evidence_alpha"] == pytest.approx(0.025)
    assert metadata["evidence_tested_at"]


def test_reflection_stores_every_qualifying_pattern_not_only_the_top_one():
    brain = learning_brain(exit_execution_context=HARD_15M)
    short_win = dict(WIN_META, direction="SHORT", market_regime="BEARISH", adx_at_entry=30)
    brain.vector_memory.get_trade_metadatas.return_value = (
        [dict(WIN_META)] * 4 + [short_win] * 4 + other_regime_losses(16)
    )

    brain.trigger_reflection()

    stored_ids = [call.kwargs["rule_id"] for call in brain.vector_memory.store_semantic_rule.call_args_list]
    assert stored_ids == [
        "rule_best_long_bullish_high_adx_sl_hard_15m_tp_hard_15m",
        "rule_best_short_bearish_high_adx_sl_hard_15m_tp_hard_15m",
    ]


@pytest.mark.parametrize(
    ("trigger", "metas", "expected_stored", "expected_prefix"),
    [
        pytest.param("trigger_reflection", [dict(WIN_META)] * 4, False, "", id="four-wins"),
        pytest.param(
            "trigger_reflection",
            [dict(WIN_META)] * 5 + other_regime_losses(15),
            True,
            "rule_best_",
            id="five-wins",
        ),
        pytest.param(
            "trigger_reflection",
            [dict(WIN_META)] * 5 + [dict(LOSS_META, market_regime="BULLISH", adx_at_entry=30, pnl_pct=-1.0)] * 4,
            False,
            "",
            id="win-rate-below-sixty",
        ),
        pytest.param(
            "trigger_reflection",
            [dict(WIN_META)] * 6
            + [dict(LOSS_META, market_regime="BULLISH", adx_at_entry=30, pnl_pct=-1.0)] * 4
            + other_regime_losses(20),
            True,
            "rule_best_",
            id="win-rate-exactly-sixty",
        ),
        pytest.param("trigger_loss_reflection", [dict(LOSS_META)] * 2, False, "", id="two-losses"),
        pytest.param("trigger_loss_reflection", [dict(LOSS_META)] * 4, False, "", id="four-losses"),
        pytest.param("trigger_loss_reflection", [dict(LOSS_META)] * 5, True, "rule_corrective_", id="five-losses"),
        pytest.param(
            "trigger_ai_mistake_reflection",
            ai_mistake_cohort([dict(MISTAKE_META)] * 4),
            False,
            "",
            id="four-mistakes",
        ),
        pytest.param(
            "trigger_ai_mistake_reflection",
            ai_mistake_cohort(),
            True,
            "rule_ai_mistake_",
            id="five-mistakes",
        ),
    ],
)
def test_reflection_requires_minimum_samples_and_sixty_percent_win_rate(trigger, metas, expected_stored, expected_prefix):
    brain = learning_brain(exit_execution_context=HARD_15M)
    brain.vector_memory.get_trade_metadatas.return_value = metas
    triggers = {
        "trigger_reflection": brain.trigger_reflection,
        "trigger_loss_reflection": brain.trigger_loss_reflection,
        "trigger_ai_mistake_reflection": brain.trigger_ai_mistake_reflection,
    }

    triggers[trigger]()

    stored = brain.vector_memory.store_semantic_rule.call_args
    assert bool(stored) is expected_stored
    if expected_stored:
        assert stored.kwargs["rule_id"].startswith(expected_prefix)


def test_deactivate_semantic_rule_hides_it_from_reads_and_keeps_its_text(tmp_path):
    logger = MagicMock()
    embedding = MagicMock()
    embedding.encode.return_value = np.array([1.0, 0.0, 0.0])
    client = memory_client()
    memory = VectorMemoryService(logger, client, timeframe_minutes=240)
    rule_text = "⚠️ AVOID: LONG trades in BULLISH market exit most often via stop_loss (5 losses, n=5)."
    assert memory.store_semantic_rule(
        rule_id="rule_anti_pattern_long_bullish",
        rule_text=rule_text,
        metadata={"rule_type": "anti_pattern", "active": True, "source_pattern": "LONG|BULLISH"},
    )
    assert "LONG trades in BULLISH" in memory.get_anti_patterns_for_prompt()
    assert memory.semantic_rule_count == 1

    assert memory.deactivate_semantic_rule("rule_anti_pattern_long_bullish", "tautological key") is True

    assert memory.get_anti_patterns_for_prompt() == ""
    assert memory.get_active_rules() == []
    assert memory.semantic_rule_count == 0
    stored = memory._semantic_rules_collection.get(ids=["rule_anti_pattern_long_bullish"])
    assert stored["documents"] == [rule_text]
    metadata = stored["metadatas"][0]
    assert metadata["active"] is False
    assert metadata["deactivation_reason"] == "tautological key"
    assert metadata["deactivated_at"]
    assert memory.deactivate_semantic_rule("rule_does_not_exist", "no such rule") is False


def test_three_wins_retire_the_anti_pattern_they_contradicted(tmp_path):
    logger = MagicMock()
    embedding = MagicMock()
    embedding.encode.return_value = np.array([1.0, 0.0, 0.0])
    client = memory_client()
    memory = VectorMemoryService(logger, client, timeframe_minutes=240)
    assert memory.store_semantic_rule(
        rule_id="rule_long_bullish",
        rule_text="⚠️ AVOID: LONG trades in BULLISH market exit most often via stop_loss (2 losses, n=2).",
        metadata={"rule_type": "anti_pattern", "source_pattern": "LONG|BULLISH", "support_count": 2},
    )
    assert memory.store_semantic_rule(
        rule_id="rule_short_bearish",
        rule_text="⚠️ AVOID: SHORT trades in BEARISH market exit most often via stop_loss (2 losses, n=2).",
        metadata={"rule_type": "anti_pattern", "source_pattern": "SHORT|BEARISH", "support_count": 2},
    )
    engine = BrainReflectionEngine(
        logger=logger,
        vector_memory=memory,
        analyzer=TradePatternAnalyzer(ExitProfileResolver(ExitExecutionContext())),
        exit_profiles=ExitProfileResolver(ExitExecutionContext()),
    )
    conditions = {"direction": "LONG", "regime": "BULLISH"}

    for _ in range(2):
        assert memory.update_rule_validation_feedback(conditions, outcome="WIN") == 1
    assert engine.retire_contradicted_rules() == []

    assert memory.update_rule_validation_feedback(conditions, outcome="WIN") == 1

    assert engine.retire_contradicted_rules() == ["rule_long_bullish"]
    retired = memory._semantic_rules_collection.get(ids=["rule_long_bullish"], include=["metadatas"])
    assert retired["metadatas"][0]["deactivation_reason"] == "auto: 3 contradictions vs 0 validations"
    assert [rule["rule_id"] for rule in memory.get_active_rules()] == ["rule_short_bearish"]
    assert engine.retire_contradicted_rules() == []


def test_feedback_event_id_is_applied_once_per_rule(tmp_path):
    logger = MagicMock()
    embedding = MagicMock()
    embedding.encode.return_value = np.array([1.0, 0.0, 0.0])
    client = memory_client()
    memory = VectorMemoryService(logger, client, timeframe_minutes=240)
    assert memory.store_semantic_rule(
        rule_id="rule_long_bullish",
        rule_text="⚠️ AVOID: LONG trades in BULLISH market.",
        metadata={"rule_type": "anti_pattern", "source_pattern": "LONG|BULLISH", "support_count": 2},
    )
    conditions = {"direction": "LONG", "regime": "BULLISH"}

    assert memory.update_rule_validation_feedback(conditions, outcome="WIN", event_id="trade-1") == 1
    assert memory.update_rule_validation_feedback(conditions, outcome="WIN", event_id="trade-1") == 0
    metadata = memory._semantic_rules_collection.get(ids=["rule_long_bullish"])["metadatas"][0]
    assert metadata["contradiction_count"] == 1
    assert metadata["feedback_event_ids"] == '["trade-1"]'

    assert memory.update_rule_validation_feedback(conditions, outcome="WIN", event_id="trade-2") == 1
    metadata = memory._semantic_rules_collection.get(ids=["rule_long_bullish"])["metadatas"][0]
    assert metadata["contradiction_count"] == 2
    assert metadata["feedback_event_ids"] == '["trade-1", "trade-2"]'

    assert memory.store_semantic_rule(
        rule_id="rule_long_bullish",
        rule_text="⚠️ AVOID: refreshed LONG trades in BULLISH market.",
        metadata={"rule_type": "anti_pattern", "source_pattern": "LONG|BULLISH", "support_count": 2},
    )
    assert memory.update_rule_validation_feedback(conditions, outcome="WIN", event_id="trade-1") == 0
    refreshed = memory._semantic_rules_collection.get(ids=["rule_long_bullish"])["metadatas"][0]
    assert refreshed["contradiction_count"] == 2
    assert refreshed["feedback_event_ids"] == '["trade-1", "trade-2"]'

    broken = dict(refreshed, feedback_event_ids="{broken")
    memory._semantic_rules_collection.update(ids=["rule_long_bullish"], metadatas=[broken])
    assert memory.update_rule_validation_feedback(conditions, outcome="WIN", event_id="trade-3") == 1
    repaired = memory._semantic_rules_collection.get(ids=["rule_long_bullish"])["metadatas"][0]
    assert repaired["feedback_event_ids"] == '["trade-3"]'


def test_loss_rule_classification_flip_retires_the_superseded_sibling(tmp_path):
    logger = MagicMock()
    embedding = MagicMock()
    embedding.encode.return_value = np.array([1.0, 0.0, 0.0])
    client = memory_client()
    memory = VectorMemoryService(logger, client, timeframe_minutes=240)
    assert memory.store_semantic_rule(
        rule_id="rule_corrective_long_neutral",
        rule_text="⚡ IMPROVE: LONG trades in NEUTRAL market.",
        metadata={"rule_type": "corrective", "source_pattern": "LONG|NEUTRAL", "support_count": 2},
    )
    engine = BrainReflectionEngine(
        logger=logger,
        vector_memory=memory,
        analyzer=TradePatternAnalyzer(ExitProfileResolver(ExitExecutionContext())),
        exit_profiles=ExitProfileResolver(ExitExecutionContext()),
    )
    memory.get_trade_metadatas = MagicMock(return_value=(
        [dict(LOSS_META)] * 5
        + [dict(WIN_META, direction="SHORT", market_regime="BEARISH")] * 5
    ))

    engine.trigger_loss_reflection()

    assert [rule["rule_id"] for rule in memory.get_active_rules(n_results=10)] == [
        "rule_anti_pattern_long_neutral"
    ]
    superseded = memory._semantic_rules_collection.get(ids=["rule_corrective_long_neutral"])
    assert superseded["metadatas"][0]["active"] is False
    assert superseded["metadatas"][0]["deactivation_reason"] == (
        "auto: superseded by rule_anti_pattern_long_neutral"
    )


def test_critical_feedback_block_reaches_prompt_intact():
    brain = learning_brain(trade_count=5)
    brain.vector_memory.get_blocked_trade_feedback.return_value = FEEDBACK
    brain.vector_memory.get_context_for_prompt.return_value = "## Vector Context: similar trades"

    context = brain.get_context(MarketSnapshot(adx=25, trend_direction="BULLISH"))

    assert "## CRITICAL FEEDBACK: System Rejections" in context
    assert "### R/R Minimum Guard (2 recent):" in context
    assert "### SL Too Far (max 10%) (1 recent):" in context
    assert "### PRE-FLIGHT CHECKLIST (MANDATORY):" in context
    assert '- Your thesis: "Expecting quick bounce off support"' in context
    assert "bounce off support" in context
    assert brain.vector_memory.get_blocked_trade_feedback.call_args.kwargs == {"n": 5, "max_age_hours": 168}

    rr_lines = re.findall(
        r"Your R/R: \d+\.\d+ \| Required: \d+\.\d+ \(gap: [+-]\d+\.\d+\)",
        context,
    )
    pct_lines = re.findall(r"Your (SL|TP): \d+\.\d+% from entry", context)
    assert rr_lines == [
        "Your R/R: 1.20 | Required: 2.00 (gap: -0.80)",
        "Your R/R: 1.50 | Required: 2.50 (gap: -1.00)",
        "Your R/R: 0.67 | Required: 0.00 (gap: +0.67)",
    ]
    assert len(pct_lines) == 4
    assert count_checklist_items(context) == 3

    headers = [line for line in context.split("\n") if line.startswith("#")]
    assert headers
    for line in headers:
        assert line.startswith(("## ", "### "))
    for line in context.split("\n"):
        if line.startswith("- "):
            assert not line.endswith(" ")
            assert not line.endswith("\t")
    assert context.count("(") == context.count(")")

    positions = [
        context.index(fragment)
        for fragment in (
            "### Confidence Calibration:",
            "CRITICAL FEEDBACK",
            "## Vector Context",
        )
    ]
    assert positions == sorted(positions)


def test_brain_renders_the_declared_scope_of_a_rule():
    brain = learning_brain(trade_count=5)
    brain.vector_memory.get_active_rules.return_value = [
        {
            "similarity": 80,
            "metadata": {
                "rule_type": "best_practice",
                "direction": "SHORT",
                "regime": "BEARISH",
                "adx_bucket": "HIGH_ADX",
                **SUPPORTED_RULE_EVIDENCE,
            },
            "text": "SHORT trades perform well in BEARISH market with High ADX",
        },
    ]

    context = brain.get_context(MarketSnapshot(adx=40, trend_direction="BEARISH"))

    assert "- [SHORT / BEARISH / HIGH_ADX] SHORT trades perform well" in context
    assert "⚠️ [SHORT / BEARISH / HIGH_ADX]" not in context


def test_brain_recall_telemetry_reports_what_reached_the_prompt():
    brain = learning_brain(trade_count=7)
    brain.vector_memory.semantic_rule_count = 4
    brain.vector_memory.get_active_rules.return_value = [
        {
            "similarity": 85,
            "metadata": {
                "rule_type": "best_practice",
                "regime": "BEARISH",
                "adx_bucket": "HIGH_ADX",
                **SUPPORTED_RULE_EVIDENCE,
            },
            "text": "SHORT trades perform well in BEARISH market",
        },
        {
            "similarity": 60,
            "metadata": {"rule_type": "anti_pattern", "regime": "BULLISH"},
            "text": "LONG trades in BULLISH market exit via stop_loss",
        },
    ]
    brain.vector_memory.get_blocked_trade_feedback.return_value = "## CRITICAL FEEDBACK: System Rejections"

    brain.get_context(MarketSnapshot(adx=40, trend_direction="BEARISH"))

    message, *arguments = brain.logger.info.call_args.args
    assert message.startswith("Brain recall: trades=")
    assert arguments[:6] == [7, 4, 1, 1, 0, 1]
    assert arguments[6] is True
    assert arguments[7] is False
    assert arguments[8] > 0


def test_a_rule_learned_in_another_regime_is_left_out_of_the_prompt():
    brain = learning_brain(trade_count=5)
    brain.vector_memory.get_active_rules.return_value = [
        {
            "similarity": 90,
            "metadata": {"rule_type": "anti_pattern", "regime": "BULLISH"},
            "text": "LONG trades in BULLISH market exit most often via stop_loss",
        },
        {
            "similarity": 80,
            "metadata": {
                "rule_type": "best_practice",
                "regime": "BEARISH",
                "adx_bucket": "HIGH_ADX",
                **SUPPORTED_RULE_EVIDENCE,
            },
            "text": "SHORT trades perform well in BEARISH market",
        },
    ]

    context = brain.get_context(MarketSnapshot(adx=40, trend_direction="BEARISH"))

    assert "SHORT trades perform well" in context
    assert "LONG trades in BULLISH" not in context
    assert "scope mismatch" not in context


def test_a_rule_that_stops_passing_its_evidence_is_withheld_and_can_recover(tmp_path):
    from src.trading.brain_patterns import rule_evidence_supported

    logger = MagicMock()
    embedding = MagicMock()
    embedding.encode.return_value = np.array([1.0, 0.0, 0.0])
    client = memory_client()
    memory = VectorMemoryService(logger, client, timeframe_minutes=240)
    brain = TradingBrainService(
        logger, MagicMock(), memory, timeframe_minutes=240,
        tightening_policy=make_policy(),
        prompt_budget=PromptBudgetPolicy(TokenCounter(), logger),
    )
    rest_wins = [dict(WIN_META, direction="SHORT", market_regime="BEARISH")] * 8
    rest_losses = [dict(LOSS_META)] * 12
    metas = [dict(WIN_META)] * 5 + rest_wins + rest_losses
    memory.get_trade_metadatas = MagicMock(return_value=metas)
    rule_id = "rule_best_long_bullish_high_adx_sl_unknown_unknown_tp_unknown_unknown"

    brain.trigger_reflection()

    first = {rule["rule_id"]: rule for rule in memory.get_active_rules(n_results=10)}[rule_id]
    assert rule_evidence_supported(first["metadata"]) is True
    assert first["metadata"]["wins"] == 5
    assert first["metadata"]["losses"] == 0
    assert "5 wins, 0 losses" in first["text"]
    created_at = first["metadata"]["created_at"]
    assert memory.update_rule_validation_feedback(
        {
            "direction": "LONG",
            "regime": "BULLISH",
            "adx_bucket": "HIGH_ADX",
            "exit_profile_key": "sl_unknown_unknown|tp_unknown_unknown",
        },
        "LOSS",
    ) == 1

    metas = [dict(WIN_META)] * 5 + [dict(LOSS_META, market_regime="BULLISH", adx_at_entry=30)] + rest_wins + [
        dict(meta) for meta in rest_wins[:4]
    ] + rest_losses
    memory.get_trade_metadatas.return_value = metas
    brain.trigger_reflection()

    failed = {rule["rule_id"]: rule for rule in memory.get_active_rules(n_results=10)}[rule_id]
    assert failed["metadata"]["wins"] == 5
    assert failed["metadata"]["losses"] == 1
    assert rule_evidence_supported(failed["metadata"]) is False
    assert failed["metadata"]["evidence_alpha"] == 0.0
    assert failed["metadata"]["evidence_p_value"] == pytest.approx(0.15632183908045977)
    assert failed["metadata"]["contradiction_count"] == 1
    assert failed["metadata"]["created_at"] == created_at
    assert "not confirmed as best practice" in failed["text"]
    assert "5 wins, 1 losses" in failed["text"]
    assert "100% win rate" not in failed["text"]

    metas = metas + [dict(WIN_META)] * 5
    memory.get_trade_metadatas.return_value = metas
    brain.trigger_reflection()

    recovered = {rule["rule_id"]: rule for rule in memory.get_active_rules(n_results=10)}[rule_id]
    assert recovered["metadata"]["wins"] == 10
    assert recovered["metadata"]["losses"] == 1
    assert rule_evidence_supported(recovered["metadata"]) is True
    assert recovered["metadata"]["evidence_p_value"] == pytest.approx(0.0218, abs=0.0001)
    assert recovered["metadata"]["evidence_alpha"] == pytest.approx(0.025)
    assert recovered["metadata"]["contradiction_count"] == 1
    assert recovered["metadata"]["created_at"] == created_at
    assert "perform well" in recovered["text"]


def test_critical_feedback_survives_unicode_and_token_budget_truncation():
    brain = learning_brain(trade_count=5)
    brain.context_provider.prompt_budget.brain_max_tokens = 1500
    brain.vector_memory.get_blocked_trade_feedback.return_value = (
        "## CRITICAL FEEDBACK: System Rejections\n\nUnicode: émoji ✓ • ★\n"
    )

    context = brain.get_context(MarketSnapshot(adx=25))

    assert "émoji ✓ • ★" in context
    assert "CRITICAL FEEDBACK" in context
    assert TRUNCATION_MARKER not in context

    brain.vector_memory.get_blocked_trade_feedback.return_value = (
        "## CRITICAL FEEDBACK: System Rejections\n\n"
        + "\n\n".join(f"entry {index}: " + "x" * 120 for index in range(150))
    )

    feedback = brain.vector_memory.get_blocked_trade_feedback.return_value
    budget = brain.context_provider.prompt_budget
    assert budget.token_counter.count_tokens(feedback) > budget.brain_max_tokens
    with pytest.raises(PromptBudgetExceeded, match="Protected brain context") as error:
        brain.get_context(MarketSnapshot(adx=25))
    assert str(error.value) == "Protected brain context exceeds 1500 estimated tokens; no lesson was cut"

    brain.vector_memory.get_blocked_trade_feedback.return_value = (
        "## CRITICAL FEEDBACK: System Rejections\n" + "x" * 20000
    )

    feedback = brain.vector_memory.get_blocked_trade_feedback.return_value
    assert budget.token_counter.count_tokens(feedback) > budget.brain_max_tokens
    with pytest.raises(PromptBudgetExceeded, match="Protected brain context") as error:
        brain.get_context(MarketSnapshot(adx=25))
    assert str(error.value) == "Protected brain context exceeds 1500 estimated tokens; no lesson was cut"


def test_empty_brain_context_only_contains_the_regime_risk_profile():
    brain = learning_brain()

    context = brain.get_context(MarketSnapshot(adx=25, trend_direction="BULLISH"))

    assert context.startswith("\n## ACTIVE RISK PROFILE: NEUTRAL")
    assert "Profile reason: ATR unmeasured (risk sizing assumes 2.0%)" in context
    assert "###" not in context
    assert "Trading Brain" not in context
    assert "CRITICAL FEEDBACK" not in context
    assert brain.vector_memory.get_active_rules.call_args.kwargs == {
        "n_results": None,
    }


def _closed_metas(wins: int, losses: int) -> list[dict[str, str]]:
    return [{"outcome": "WIN"}] * wins + [{"outcome": "LOSS"}] * losses


@pytest.mark.parametrize("direction", ["LONG", "SHORT"])
def test_sl_decay_chroma_round_trip_expires_to_config_and_updates_prompt(tmp_path, monkeypatch, direction):
    logger = MagicMock()
    embedding = MagicMock()
    embedding.encode.return_value = np.array([1.0, 0.0, 0.0])
    client = memory_client()
    memory = VectorMemoryService(logger, client, timeframe_minutes=240)
    config = make_config(TIMEFRAME="4h")
    policy = StopLossTighteningPolicy.from_config(config)
    brain = TradingBrainService(logger, MagicMock(), memory, timeframe_minutes=240, tightening_policy=policy)
    now = datetime.now(UTC)
    for index in range(10):
        position = make_position(
            direction=direction, entry_time=now - timedelta(days=2, minutes=index),
            stop_loss=49000.0 if direction == "LONG" else 51000.0,
            take_profit=52000.0 if direction == "LONG" else 48000.0,
        )
        current = 51000.0 if direction == "LONG" else 49000.0
        new_sl = 49500.0 if direction == "LONG" else 50500.0
        brain.experience_recorder.track_position_update(
            position, position.stop_loss, position.take_profit, new_sl, position.take_profit,
            current, 2.0, make_market_conditions(),
            tightening_evaluation=policy.evaluate_update(position, new_sl, current, 240),
            timeframe_minutes=240,
        )
        brain.experience_recorder.record_closed_trade(
            position, current, "analysis_signal", make_market_conditions(),
        )
    clock = [1000.0]
    wall = [datetime.now(UTC)]
    monkeypatch.setattr("src.trading.brain_context.monotonic", lambda: clock[0])
    monkeypatch.setattr("src.trading.vector_memory_analytics.datetime", MagicMock(now=lambda *_: wall[0]))
    first = brain.get_dynamic_thresholds()
    assert first["sl_tightening_source"] == "brain"
    assert first["sl_tightening"]["sample_count"] == 10
    assert first["sl_tightening"]["effective_sample_count"] == pytest.approx(10)
    template = TemplateManager(config, logger, TimeframeValidator)
    assert "source: brain" in template.build_system_prompt("4h", dynamic_thresholds=first)
    wall[0] += timedelta(days=57)
    clock[0] += 300
    expired = brain.get_dynamic_thresholds()
    assert memory.experience_count == 20
    assert expired["sl_tightening_source"] == "config"
    assert expired["sl_tightening_pct"] == 15
    assert "learned_threshold" not in expired["sl_tightening"]
    assert "15%+" in template.build_system_prompt("4h", dynamic_thresholds=expired)
    assert "source: config" in template.build_system_prompt("4h", dynamic_thresholds=expired)
