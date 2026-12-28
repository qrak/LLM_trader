

import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, PropertyMock, patch

import numpy as np
import pytest

from src.trading.brain_exit_profiles import ExitProfileResolver
from src.trading.brain_patterns import TradePatternAnalyzer
from src.trading.data_models import ExitExecutionContext, VectorSearchResult
from src.trading.vector_memory import VectorMemoryService, brain_store_path
from src.trading.vector_memory_context import VectorMemoryContextMixin
from src.utils.indicator_classifier import classify_rsi_label
from tests.conftest import null_logger


class ServiceDouble(VectorMemoryService):
    _collection: Any
    _semantic_rules_collection: Any
    _blocked_collection: Any


def make_service(timeframe_minutes: int = 240) -> ServiceDouble:

    service = ServiceDouble(
        logger=null_logger(),
        chroma_client=MagicMock(),
        timeframe_minutes=timeframe_minutes,
    )
    service._initialized = True
    service._collection = MagicMock()
    service._semantic_rules_collection = MagicMock()
    service._blocked_collection = MagicMock()
    return service


class MemoryCollection:
    def __init__(self, rows: list[tuple[str, dict]] | None = None, failure: str = "") -> None:
        self._rows = list(rows or [])
        self._failure = failure

    def count(self) -> int:
        if self._failure == "count":
            raise RuntimeError("collection unavailable")
        return len(self._rows)

    def get(self, include=None, where=None, limit=None) -> dict:
        if self._failure == "get":
            raise RuntimeError("collection unavailable")
        return {
            "ids": [row_id for row_id, _ in self._rows],
            "metadatas": [meta for _, meta in self._rows],
        }

    def delete(self, ids) -> None:
        doomed = set(ids)
        self._rows = [(row_id, meta) for row_id, meta in self._rows if row_id not in doomed]


def build_document(**overrides) -> str:

    values = {
        "direction": "LONG",
        "symbol": "BTC/USDC",
        "outcome": "WIN",
        "pnl_pct": 5.0,
        "confidence": "HIGH",
        "reasoning": "Test trade",
        "close_reason": "take_profit",
        "market_context": "BULLISH + High ADX + MEDIUM Volatility",
        "adx": None,
        "rsi": None,
        "atr_pct": None,
        "volatility": "MEDIUM",
        "macd_signal": "BULLISH",
        "bb_position": "UPPER",
        "rr_ratio": 2.0,
        "sl_pct": 1.5,
        "tp_pct": 3.0,
        "market_sentiment": "NEUTRAL",
        "order_book_bias": "BALANCED",
        "max_profit_pct": 6.0,
        "max_drawdown_pct": -1.0,
        "factor_scores": {},
    }
    values.update(overrides)
    return VectorMemoryService._build_experience_document(**values)


def store(service: VectorMemoryService, **overrides) -> bool:

    payload = {
        "trade_id": "trade-1",
        "market_context": "BULLISH + High ADX",
        "outcome": "WIN",
        "pnl_pct": 4.2,
        "direction": "LONG",
        "confidence": "HIGH",
        "reasoning": "Momentum continuation",
        "symbol": "BTC/USDC",
        "close_reason": "take_profit",
    }
    payload.update(overrides)
    return service.store_experience(**payload)


def store_blocked(service: VectorMemoryService, **overrides) -> bool:

    payload = {
        "guard_type": "rr_minimum",
        "direction": "LONG",
        "confidence": "HIGH",
        "suggested_rr": 1.1,
        "required_rr": 1.5,
        "suggested_sl_pct": 0.02,
        "suggested_tp_pct": 0.03,
        "suggested_sl": 49000.0,
        "suggested_tp": 51000.0,
        "current_price": 50000.0,
        "volatility_level": "MEDIUM",
        "reasoning_snippet": "bad rr",
    }
    payload.update(overrides)
    return service.store_blocked_trade(**payload)


QUERY_DOCUMENT = (
    "BEARISH + Medium ADX + MEDIUM Volatility + RSI WEAK + MACD BEARISH + Volume DISTRIBUTION "
    "Indicators: ADX=23.9 (Medium ADX) | RSI=36.2 (WEAK) | Vol=MEDIUM | MACD=BEARISH | BB=MIDDLE "
    "| Chop=41 (Transitional) | VolState=DISTRIBUTION | STrend=Bullish "
    "Structure: VWAP=60831.64 | MFI=45.4 | CMF=-0.118"
)


def matching_meta(**overrides) -> dict:
    meta = {
        "trend_direction_at_entry": "BEARISH",
        "adx_at_entry": 24.5,
        "rsi_at_entry": 35.0,
        "volatility_level": "MEDIUM",
        "macd_signal": "BEARISH",
        "bb_pos": "MIDDLE",
        "volume_state": "DISTRIBUTION",
        "supertrend_signal": "Bullish",
        "choppiness_at_entry": 45.0,
        "atr_percentage_at_entry": 2.4,
    }
    meta.update(overrides)
    return meta


def mismatched_meta() -> dict:
    return matching_meta(
        trend_direction_at_entry="BULLISH",
        adx_at_entry=40.0,
        rsi_at_entry=75.0,
        volatility_level="LOW",
        macd_signal="BULLISH",
        bb_pos="UPPER",
        volume_state="ACCUMULATION",
        supertrend_signal="Bearish",
        choppiness_at_entry=70.0,
        atr_percentage_at_entry=6.0,
    )


def experience(similarity: float, metadata: dict[str, Any] | None = None) -> VectorSearchResult:

    meta = {
        "outcome": "LOSS",
        "pnl_pct": -1.28,
        "direction": "LONG",
        "market_context": "NEUTRAL + Medium ADX + LOW Volatility + MACD BEARISH",
        "reasoning": "Mean-reversion buy at range support",
        **matching_meta(),
    }
    meta.update(metadata or {})
    return VectorSearchResult(
        id="exp-1",
        document="doc-1",
        similarity=similarity,
        recency=85.0,
        hybrid_score=similarity,
        metadata=meta,
    )


def gated_prompt(service, experiences, brain_trades, atr_pct=None) -> str:

    with patch.object(
        VectorMemoryService, "trade_count", new_callable=PropertyMock, return_value=brain_trades
    ), patch.object(service, "retrieve_similar_experiences", return_value=experiences), patch.object(
        service, "get_anti_patterns_for_prompt", return_value=""
    ):
        return service.get_context_for_prompt(
            QUERY_DOCUMENT, k=3, display_context="BULLISH + High ADX", current_atr_percentage=atr_pct
        )


def threshold_row(outcome: str, adx: int, rr: float, sl: float) -> dict:

    return {
        "outcome": outcome,
        "confidence": "HIGH",
        "adx_at_entry": adx,
        "rr_ratio": rr,
        "sl_distance_pct": sl,
    }


ADX_AND_CONFIDENCE = {
    "ids": ["1", "2", "3", "4", "5", "6", "7", "8", "9"],
    "metadatas": [
        {"outcome": "WIN", "pnl_pct": 3.0, "confidence": "HIGH", "adx_at_entry": 28},
        {"outcome": "WIN", "pnl_pct": 2.5, "confidence": "HIGH", "adx_at_entry": 27},
        {"outcome": "WIN", "pnl_pct": 1.8, "confidence": "HIGH", "adx_at_entry": 26},
        {"outcome": "LOSS", "pnl_pct": -0.5, "confidence": "HIGH", "adx_at_entry": 29},
        {"outcome": "WIN", "pnl_pct": 1.0, "confidence": "HIGH", "adx_at_entry": 24},
        {"outcome": "LOSS", "pnl_pct": -1.0, "confidence": "HIGH", "adx_at_entry": 24},
        {"outcome": "LOSS", "pnl_pct": -1.2, "confidence": "MEDIUM", "adx_at_entry": 18},
        {"outcome": "LOSS", "pnl_pct": -0.8, "confidence": "MEDIUM", "adx_at_entry": 17},
        {"outcome": "WIN", "pnl_pct": 0.6, "confidence": "MEDIUM", "adx_at_entry": 19},
    ],
}

THRESHOLD_LEARNING = {
    "ids": [str(index) for index in range(1, 12)],
    "metadatas": [
        threshold_row("WIN", 28, 2.2, 0.02),
        threshold_row("WIN", 27, 2.0, 0.025),
        threshold_row("WIN", 26, 1.8, 0.03),
        threshold_row("LOSS", 29, 1.2, 0.015),
        threshold_row("WIN", 30, 1.9, 0.02),
        threshold_row("LOSS", 18, 1.1, 0.02),
        threshold_row("LOSS", 17, 1.0, 0.02),
        threshold_row("LOSS", 16, 1.2, 0.02),
        threshold_row("WIN", 15, 1.5, 0.02),
        threshold_row("LOSS", 19, 1.1, 0.02),
        threshold_row("LOSS", 18, 1.3, 0.02),
    ],
}


def raw_snapshot(updates: list[dict], closes: list[dict]) -> dict:

    ids = [f"update_{index}" for index in range(len(updates))]
    metadatas = [{"outcome": "UPDATE", **meta} for meta in updates]
    for index, close in enumerate(closes):
        ids.append(close.get("_trade_id", f"trade_{index}"))
        metadatas.append({key: value for key, value in close.items() if key != "_trade_id"})
    return {"ids": ids, "metadatas": metadatas}


def sl_tightening_cases(count: int, outcome: str, pnl: float) -> tuple[list[dict], list[dict]]:

    trade_ids = [f"trade_pos{index}" for index in range(count)]
    timestamp = datetime.now(timezone.utc).isoformat()
    updates = [
        {
            "action_type": "SL_TRAIL",
            "is_tightening": True,
            "price_progress": 0.30,
            "position_id": f"SYM|pos{index}",
            "position_entry_trade_id": trade_ids[index],
            "timestamp": timestamp,
        }
        for index in range(count)
    ]
    closes = [
        {
            "_trade_id": trade_ids[index],
            "outcome": outcome,
            "pnl_pct": pnl,
            "position_id": f"SYM|pos{index}",
            "position_entry_trade_id": trade_ids[index],
            "timestamp": timestamp,
        }
        for index in range(count)
    ]
    return updates, closes


def test_store_experience_persists_exit_execution_metadata_and_document():
    service = make_service()
    exit_metadata = {
        "stop_loss_type": "hard",
        "stop_loss_check_interval": "15m",
        "take_profit_type": "hard",
        "take_profit_check_interval": "15m",
    }

    assert store(service, trade_id="trade-risk-1", pnl_pct=2.5, metadata=exit_metadata) is True

    payload = service._collection.upsert.call_args.kwargs
    stored = payload["metadatas"][0]
    assert payload["ids"] == ["trade-risk-1"]
    assert stored["outcome"] == "WIN"
    assert stored["stop_loss_type"] == "hard"
    assert stored["stop_loss_check_interval"] == "15m"
    assert stored["take_profit_type"] == "hard"
    assert stored["take_profit_check_interval"] == "15m"
    assert "Exit Execution: SL hard/15m | TP hard/15m" in payload["documents"][0]


def test_store_experience_sanitizes_non_finite_and_complex_metadata():
    service = make_service()
    metadata = {
        "finite_numpy": np.float64(1.25),
        "bad_nan": float("nan"),
        "bad_inf": float("inf"),
        "nested": {"value": 1},
        "items": [1, 2, 3],
        "none_value": None,
    }

    assert store(service, trade_id="trade-sanitize-1", pnl_pct=2.5, metadata=metadata) is True

    stored = service._collection.upsert.call_args.kwargs["metadatas"][0]
    assert stored["finite_numpy"] == 1.25
    assert "bad_nan" not in stored
    assert "bad_inf" not in stored
    assert "nested" not in stored
    assert "items" not in stored
    assert "none_value" not in stored


def test_store_experience_stores_update_events_without_pnl_change():
    service = make_service()
    assert (
        store(
            service,
            trade_id="update-1",
            market_context="NEUTRAL",
            outcome="UPDATE",
            pnl_pct=0.0,
            confidence="MEDIUM",
            reasoning="updating SL",
            metadata={"pnl_pct": 0.0},
            close_reason="",
        )
        is True
    )
    stored = service._collection.upsert.call_args.kwargs["metadatas"][0]
    assert stored["outcome"] == "UPDATE"
    assert stored["pnl_pct"] == 0.0
    assert "close_reason" not in stored


def test_store_guard_rejection_records_reason_and_feedback_kind():
    service = make_service()
    stored = service.store_guard_rejection(
        guard_type="configured_symbol", direction="LONG", confidence="HIGH",
        reason="symbol blocked", metadata={"symbol": "BTC/USDC"},
    )
    assert stored is True
    metadata = service._blocked_collection.upsert.call_args.kwargs["metadatas"][0]
    assert metadata["guard_type"] == "configured_symbol"
    assert metadata["feedback_kind"] == "guard_rejection"
    assert metadata["reason"] == "symbol blocked"
    assert metadata["symbol"] == "BTC/USDC"


def test_guard_rejection_feedback_renders_system_block():
    service = make_service()
    event = {
        "id": "blocked-1",
        "guard_type": "configured_symbol",
        "direction": "LONG",
        "confidence": "HIGH",
        "reason": "symbol blocked",
        "reasoning_snippet": "symbol blocked",
        "feedback_kind": "guard_rejection",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    service._blocked_collection.count.return_value = 1
    service._blocked_collection.get.return_value = {
        "ids": ["blocked-1"], "metadatas": [event], "documents": ["BLOCKED LONG trade by configured_symbol"],
    }
    feedback = service.get_blocked_trade_feedback()
    assert "System block: symbol blocked" in feedback


def test_blocked_trade_feedback_labels_initial_sl_minimum():
    memory = MagicMock()
    memory.get_recent_blocked_trades.return_value = [
        {
            "guard_type": "sl_initial_min", "direction": "LONG",
            "confidence": "HIGH", "volatility_level": "MEDIUM",
            "reason": "SL distance 0.20 below initial SL minimum 1.00",
            "reasoning_snippet": "SL distance 0.20 below initial SL minimum 1.00",
            "feedback_kind": "guard_rejection",
        },
    ]

    feedback = VectorMemoryService.get_blocked_trade_feedback(memory, n=5, max_age_hours=168)

    assert "Initial SL Too Tight (1 ATR / 1% / costs) (1 recent):" in feedback
    assert "System block: SL distance 0.20 below initial SL minimum 1.00" in feedback


def test_service_setup_outage_disables_every_store_and_read():

    client = MagicMock()
    client.get_or_create_collection.side_effect = RuntimeError("chroma unavailable")
    service = VectorMemoryService(
        logger=null_logger(),
        chroma_client=client,
        timeframe_minutes=240,
    )

    assert service._ensure_initialized() is False
    assert store(service) is False
    assert store_blocked(service) is False
    assert service.retrieve_similar_experiences("BULLISH") == []
    assert service.get_direction_bias() is None
    assert service.prune_aged_documents() == {}
    assert service.semantic_rule_count == 0


def test_store_experience_upserts_one_row_per_trade_id():

    service = make_service()
    assert store(service, trade_id="trade-dup", outcome="WIN") is True
    assert store(service, trade_id="trade-dup", outcome="LOSS", pnl_pct=-2.0) is True

    calls = service._collection.upsert.call_args_list
    assert [call.kwargs["ids"] for call in calls] == [["trade-dup"], ["trade-dup"]]
    assert [call.kwargs["metadatas"][0]["outcome"] for call in calls] == ["WIN", "LOSS"]


def test_experience_exists_reads_only_the_requested_trade_id():
    service = make_service()
    service._collection.get.return_value = {"ids": ["trade-1"], "metadatas": [{}]}

    assert service.experience_exists("trade-1") is True
    service._collection.get.assert_called_once_with(ids=["trade-1"], include=["metadatas"])

    service._collection.get.return_value = {"ids": [], "metadatas": []}
    assert service.experience_exists("trade-missing") is False


def test_retrieve_orders_experiences_by_recency_when_conditions_are_not_comparable():
    service = make_service()
    service._collection.count.return_value = 10
    now = datetime.now(timezone.utc)
    older = (now - timedelta(days=max(2, service._max_age_days - 1))).isoformat()
    newer = (now - timedelta(days=1)).isoformat()
    service._collection.get.return_value = {
        "ids": ["older-better-match", "newer-slightly-weaker"],
        "documents": ["doc-1", "doc-2"],
        "metadatas": [{"timestamp": older}, {"timestamp": newer}],
    }

    with patch.object(service, "_calculate_recency_score", side_effect=[0.1, 0.9]):
        results = service.retrieve_similar_experiences("BULLISH", k=2)

    assert [result.id for result in results] == ["newer-slightly-weaker", "older-better-match"]
    assert results[0].hybrid_score > results[1].hybrid_score


def test_retrieve_excludes_experiences_beyond_max_age():
    service = make_service()
    service._collection.count.return_value = 10
    now = datetime.now(timezone.utc)
    service._collection.get.return_value = {
        "ids": ["fresh", "too-old"],
        "documents": ["doc-1", "doc-2"],
        "metadatas": [
            {"timestamp": (now - timedelta(days=1)).isoformat()},
            {"timestamp": (now - timedelta(days=service._max_age_days + 10)).isoformat()},
        ],
    }

    with patch.object(service, "_calculate_recency_score", side_effect=[0.9, 0.2]):
        results = service.retrieve_similar_experiences("BULLISH", k=5)

    assert [item.id for item in results] == ["fresh"]


def test_context_for_prompt_renders_header_limited_data_and_anti_patterns():
    service = make_service()
    experiences = [
        VectorSearchResult(
            id="exp-1",
            document="doc-1",
            similarity=42.0,
            recency=60.0,
            hybrid_score=47.4,
            metadata={
                "outcome": "LOSS",
                "pnl_pct": -1.5,
                "direction": "SHORT",
                "market_context": "BEARISH + Low ADX",
                "reasoning": "Fade failed breakdown",
                **mismatched_meta(),
            },
        ),
        VectorSearchResult(
            id="exp-2",
            document="doc-2",
            similarity=35.0,
            recency=55.0,
            hybrid_score=41.0,
            metadata={
                "outcome": "WIN",
                "pnl_pct": 2.3,
                "direction": "LONG",
                "market_context": "RANGING + Medium ADX",
                "reasoning": "Quick mean reversion",
                **mismatched_meta(),
            },
        ),
    ]
    anti_patterns = (
        "⚠️ AVOID PATTERNS (learned from losses):\n"
        "  - Avoid weak breakouts into resistance"
    )

    with patch.object(
        VectorMemoryService, "trade_count", new_callable=PropertyMock, return_value=8
    ), patch.object(
        service, "retrieve_similar_experiences", return_value=experiences
    ), patch.object(
        service, "get_anti_patterns_for_prompt", return_value=anti_patterns
    ):
        prompt = service.get_context_for_prompt(
            "BEARISH", k=2, display_context="BEARISH + Low ADX"
        )

    assert (
        f"RELEVANT PAST EXPERIENCES (Context: BEARISH + Low ADX, "
        f"active window: last {service._max_age_days} days):" in prompt
    )
    assert "LIMITED DATA" in prompt
    assert "below 50% condition match" in prompt
    assert "SHORT trade" in prompt
    assert "- Result: LOSS (-1.50%)" in prompt
    assert "Avoid weak breakouts into resistance" in prompt


def test_store_semantic_rule_persists_lifecycle_metadata():
    service = make_service()

    assert (
        service.store_semantic_rule(
            rule_id="rule-1",
            rule_text="Prefer long setups with aligned momentum",
            metadata={"rule_type": "best_practice", "win_rate": 66.7},
        )
        is True
    )

    payload = service._semantic_rules_collection.upsert.call_args.kwargs
    stored = payload["metadatas"][0]
    assert payload["ids"] == ["rule-1"]
    assert stored["active"] is True
    assert stored["rule_type"] == "best_practice"
    assert stored["win_rate"] == 66.7
    assert "timestamp" in stored
    assert "created_at" in stored
    assert stored["support_count"] == 0
    assert stored["validation_hit_count"] == 0
    assert stored["contradiction_count"] == 0
    assert stored["source_timeframe_minutes"] == 240
    assert stored["source_timeframe_bucket"] == "swing"


def test_restoring_a_rule_keeps_the_evidence_and_retirement_it_accumulated():
    service = make_service()
    service._semantic_rules_collection.get.return_value = {
        "ids": ["rule-trend"],
        "metadatas": [
            {
                "rule_type": "best_practice",
                "active": False,
                "created_at": "2026-01-01T00:00:00+00:00",
                "timestamp": "2026-01-01T00:00:00+00:00",
                "validation_hit_count": 4,
                "contradiction_count": 2,
                "last_contradicted_at": "2026-02-01T00:00:00+00:00",
            }
        ],
    }

    assert service.store_semantic_rule("rule-trend", "Trend continuation after a pullback") is True

    stored = service._semantic_rules_collection.upsert.call_args.kwargs["metadatas"][0]
    assert stored["validation_hit_count"] == 4
    assert stored["contradiction_count"] == 2
    assert stored["last_contradicted_at"] == "2026-02-01T00:00:00+00:00"
    assert stored["created_at"] == "2026-01-01T00:00:00+00:00"
    assert stored["active"] is False


def test_get_active_rules_downweights_stale_rule():
    service = make_service()
    service._semantic_rules_collection.count.return_value = 2
    now = datetime.now(timezone.utc)
    stale = {
        "rule_type": "best_practice",
        "timestamp": (now - timedelta(days=90)).isoformat(),
        "source_trades": 10,
        "win_rate": 70.0,
        "expectancy_pct": 1.0,
    }
    fresh = {**stale, "timestamp": now.isoformat()}
    service._semantic_rules_collection.get.return_value = {
        "ids": ["rule-old", "rule-fresh"],
        "documents": ["Old rule", "Fresh rule"],
        "metadatas": [stale, fresh],
    }

    rules = service.get_active_rules(n_results=2)

    assert [rule["rule_id"] for rule in rules] == ["rule-fresh", "rule-old"]
    assert rules[0]["metadata"]["freshness_label"] == "fresh"
    assert rules[1]["metadata"]["freshness_label"] == "legacy"
    assert rules[0]["final_score"] > rules[1]["final_score"]


def test_update_rule_validation_feedback_updates_support_and_contradiction_counts():
    service = make_service()
    service._semantic_rules_collection.count.return_value = 2
    now = datetime.now(timezone.utc).isoformat()
    service._semantic_rules_collection.get.return_value = {
        "ids": ["rule-best", "rule-avoid"],
        "metadatas": [
            {"rule_type": "best_practice", "timestamp": now, "validation_hit_count": 1, "regime": "BULLISH"},
            {
                "rule_type": "anti_pattern",
                "timestamp": now,
                "contradiction_count": 2,
                "direction": "LONG",
                "regime": "BULLISH",
            },
        ],
    }

    updated = service.update_rule_validation_feedback({"direction": "LONG", "regime": "BULLISH"}, outcome="WIN")

    assert updated == 2
    update_kwargs = service._semantic_rules_collection.update.call_args.kwargs
    assert update_kwargs["ids"] == ["rule-best", "rule-avoid"]
    best_meta, avoid_meta = update_kwargs["metadatas"]
    assert best_meta["validation_hit_count"] == 2
    assert "last_validated_at" in best_meta
    assert avoid_meta["contradiction_count"] == 3
    assert "last_contradicted_at" in avoid_meta


def test_a_loss_confirms_a_corrective_rule_instead_of_contradicting_it():
    service = make_service()
    service._semantic_rules_collection.count.return_value = 1
    service._semantic_rules_collection.get.return_value = {
        "ids": ["rule-corrective"],
        "metadatas": [
            {
                "rule_type": "corrective",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "contradiction_count": 1,
            }
        ],
    }

    service.update_rule_validation_feedback({"regime": "BULLISH"}, outcome="LOSS")

    meta = service._semantic_rules_collection.update.call_args.kwargs["metadatas"][0]
    assert meta["validation_hit_count"] == 1
    assert meta["contradiction_count"] == 1
    assert "last_validated_at" in meta


def test_update_rule_validation_feedback_scopes_rules_by_their_derived_conditions():
    service = make_service()
    service._semantic_rules_collection.count.return_value = 2
    service._semantic_rules_collection.get.return_value = {
        "ids": ["rule-bullish", "rule-bearish"],
        "metadatas": [
            {"rule_type": "anti_pattern", "source_pattern": "LONG|BULLISH|sl_hard_15m|tp_hard_15m"},
            {"rule_type": "anti_pattern", "source_pattern": "SHORT|BEARISH|sl_hard_15m|tp_hard_15m"},
        ],
    }

    updated = service.update_rule_validation_feedback(
        {"direction": "SHORT", "regime": "BEARISH"}, outcome="LOSS"
    )

    assert updated == 1
    assert service._semantic_rules_collection.update.call_args.kwargs["ids"] == ["rule-bearish"]


def test_rule_feedback_updates_every_matching_rule():
    service = make_service()
    metadatas = [
        {"rule_type": "anti_pattern", "direction": "LONG", "regime": "BULLISH"}
        for _ in range(6)
    ]
    service._semantic_rules_collection.count.return_value = len(metadatas)
    service._semantic_rules_collection.get.return_value = {
        "ids": [f"rule-{index}" for index in range(len(metadatas))],
        "metadatas": metadatas,
    }

    updated = service.update_rule_validation_feedback(
        {"direction": "LONG", "regime": "BULLISH"}, outcome="LOSS"
    )

    assert updated == 6
    assert service._semantic_rules_collection.update.call_args.kwargs["ids"] == [
        f"rule-{index}" for index in range(len(metadatas))
    ]


def test_rule_feedback_failure_is_raised_for_retry():
    service = make_service()
    service._semantic_rules_collection.count.side_effect = RuntimeError("chroma down")

    with pytest.raises(RuntimeError, match="chroma down"):
        service.update_rule_validation_feedback({"regime": "BULLISH"}, outcome="WIN")

    service.logger.error.assert_called_once()


def test_compute_optimal_thresholds_learns_expected_values():
    service = make_service()
    service._collection.get.side_effect = [
        ADX_AND_CONFIDENCE,
        THRESHOLD_LEARNING,
        ADX_AND_CONFIDENCE,
    ]

    thresholds = service.compute_optimal_thresholds(min_sample_size=2)

    assert thresholds["adx_strong_threshold"] == 25
    assert thresholds["adx_weak_threshold"] == 22
    assert thresholds["min_rr_recommended"] == 1.5
    assert thresholds["rr_strong_setup"] == 2.0
    assert "rr_borderline_min" not in thresholds


def test_compute_optimal_thresholds_raises_rr_floor_after_losses_without_wins():
    service = make_service()
    service.compute_adx_performance = MagicMock(return_value={})
    service.compute_confidence_stats = MagicMock(return_value={})
    service._learn_position_size_threshold = MagicMock()
    service._learn_confluence_thresholds = MagicMock()
    service._learn_alignment_thresholds = MagicMock()
    service._learn_sl_tightening_threshold = MagicMock()
    service._collection.get.return_value = {
        "ids": [str(index) for index in range(10)],
        "metadatas": [{"outcome": "LOSS", "rr_ratio": 0.7} for _ in range(10)],
    }

    thresholds = service.compute_optimal_thresholds()

    assert thresholds["rr_borderline_min"] == 1.0


def test_prune_removes_aged_experiences_and_blocked_trades():
    service = make_service()
    now = datetime.now(timezone.utc)
    old = (now - timedelta(days=200)).isoformat()
    fresh = (now - timedelta(days=5)).isoformat()
    service._collection = MemoryCollection(
        [
            ("exp_old", {"timestamp": old, "outcome": "WIN"}),
            ("exp_fresh", {"timestamp": fresh, "outcome": "LOSS"}),
        ]
    )
    service._blocked_collection = MemoryCollection(
        [
            ("blk_old", {"timestamp": old}),
            ("blk_fresh", {"timestamp": fresh}),
        ]
    )
    service._semantic_rules_collection = MemoryCollection([])

    removed = service.prune_aged_documents()

    assert removed == {
        "trading_experiences": 1,
        "semantic_rules": 0,
        "system_constraints_rejections": 1,
    }
    assert service._collection.count() == 1
    assert service._blocked_collection.count() == 1
    assert service._collection.get()["ids"] == ["exp_fresh"]


def test_prune_preserves_active_semantic_rules_even_when_old():
    service = make_service()
    old = (datetime.now(timezone.utc) - timedelta(days=250)).isoformat()
    service._collection = MemoryCollection([])
    service._blocked_collection = MemoryCollection([])
    service._semantic_rules_collection = MemoryCollection(
        [
            ("rule_old_active", {"timestamp": old, "active": True}),
            ("rule_old_inactive", {"timestamp": old, "active": False}),
        ]
    )

    removed = service.prune_aged_documents()

    assert removed == {
        "trading_experiences": 0,
        "semantic_rules": 1,
        "system_constraints_rejections": 0,
    }
    assert service._semantic_rules_collection.get()["ids"] == ["rule_old_active"]


def sl_decay_snapshot(ages: list[float], pnls: list[float]) -> dict:
    now = datetime.now(timezone.utc)
    updates, closes = sl_tightening_cases(len(ages), "WIN", 1.0)
    for update, close, age, pnl in zip(updates, closes, ages, pnls, strict=True):
        timestamp = (now - timedelta(days=age)).isoformat()
        update["timestamp"] = timestamp
        close["timestamp"] = timestamp
        close["pnl_pct"] = pnl
        close["outcome"] = "WIN" if pnl > 0 else "LOSS"
    return raw_snapshot(updates, closes)


def test_sl_decay_weights_outcomes_instead_of_using_unweighted_mean():
    snapshot = sl_decay_snapshot([0] * 6 + [28] * 6, [-1.0] * 6 + [2.0] * 6)
    thresholds = {}
    make_service()._learn_sl_tightening_threshold(snapshot, 5, thresholds)
    assert "sl_tightening" not in thresholds


def test_condition_match_score_is_full_when_every_condition_matches():
    assert make_service().condition_match_score(matching_meta(), QUERY_DOCUMENT, 2.4) == 100.0


def test_condition_match_score_counts_each_mismatch():
    meta = matching_meta(volatility_level="LOW", macd_signal="BULLISH")
    assert make_service().condition_match_score(meta, QUERY_DOCUMENT, 2.4) == 80.0


EXTENDED_QUERY_DOCUMENT = (
    "BEARISH + Medium ADX + MEDIUM Volatility Indicators: ADX=23.9 (Medium ADX) | RSI=36.2 (WEAK) | "
    "Vol=MEDIUM | MACD=BEARISH | BB=MIDDLE | VolState=DISTRIBUTION | STrend=Bullish | "
    "Chop=41 (Transitional) | TrendStr=49 Structure: Sentiment=FEAR | OB=SELL_PRESSURE | "
    "MFI=42.1 | CMF=+0.128"
)


def extended_meta(**overrides) -> dict:
    meta = matching_meta(
        mfi_at_entry=50.0,
        cmf_at_entry=0.15,
        trend_strength=52.0,
        market_sentiment="FEAR",
        order_book_bias="SELL_PRESSURE",
    )
    meta.update(overrides)
    return meta


NO_MFI_CMF_DOCUMENT = EXTENDED_QUERY_DOCUMENT.replace(" | MFI=42.1 | CMF=+0.128", "")
ZERO_MFI_CMF_DOCUMENT = EXTENDED_QUERY_DOCUMENT.replace("MFI=42.1 | CMF=+0.128", "MFI=0.0 | CMF=+0.000")


def test_prompt_labels_a_trade_by_its_condition_match():
    service = make_service()
    exp = VectorSearchResult(
        id="exp-1",
        document="doc-1",
        similarity=89.0,
        recency=85.0,
        hybrid_score=89.0,
        metadata={
            "outcome": "WIN",
            "pnl_pct": 1.0,
            "direction": "SHORT",
            "market_context": "BEARISH + Medium ADX",
            **matching_meta(),
        },
    )

    with patch.object(
        VectorMemoryService, "trade_count", new_callable=PropertyMock, return_value=8
    ), patch.object(
        service, "retrieve_similar_experiences", return_value=[exp]
    ), patch.object(service, "get_anti_patterns_for_prompt", return_value=""):
        prompt = service.get_context_for_prompt(
            QUERY_DOCUMENT, k=3, display_context="BEARISH + Medium ADX"
        )

    assert "[CONDITION MATCH 100%] SHORT trade" in prompt
    assert "[SIMILARITY" not in prompt


def test_stats_for_context_keeps_only_trades_above_the_condition_floor():
    service = make_service()
    strong = VectorSearchResult(
        "a", "doc", 90.0, 0.0, 90.0, {"outcome": "WIN", "pnl_pct": 2.0, **matching_meta()}
    )
    weak = VectorSearchResult(
        "b", "doc", 90.0, 0.0, 90.0, {"outcome": "LOSS", "pnl_pct": -2.0, **mismatched_meta()}
    )

    with patch.object(service, "retrieve_similar_experiences", return_value=[strong, weak]):
        stats = service.get_stats_for_context(QUERY_DOCUMENT)

    assert stats == {"win_rate": 100.0, "avg_pnl": 2.0, "total_trades": 1}


def test_context_ranks_condition_match_ahead_of_cosine_similarity():
    service = make_service()
    cosine_favourite = VectorSearchResult(
        "a", "doc", 95.0, 0.0, 95.0,
        {"outcome": "LOSS", "pnl_pct": -2.0, "direction": "LONG", "market_context": "cold cosine pick", **mismatched_meta()},
    )
    condition_favourite = VectorSearchResult(
        "b", "doc", 10.0, 0.0, 10.0,
        {"outcome": "WIN", "pnl_pct": 2.0, "direction": "SHORT", "market_context": "warm condition pick", **matching_meta()},
    )

    with patch.object(VectorMemoryService, "trade_count", new_callable=PropertyMock, return_value=8), patch.object(
        service, "retrieve_similar_experiences", return_value=[cosine_favourite, condition_favourite]
    ), patch.object(service, "get_anti_patterns_for_prompt", return_value=""):
        prompt = service.get_context_for_prompt(QUERY_DOCUMENT, k=5)

    assert prompt.index("warm condition pick") < prompt.index("cold cosine pick")
    assert "[CONDITION MATCH 100%]" in prompt


def test_key_insight_drops_retired_ev_statements():
    service = make_service()
    insight = experience(90.0)
    insight.metadata["reasoning"] = '(1) Confirmed rejection below supply. (3) Watch 60694 break toward 58600. P(win) 0.53 setup estimate; EV approx +1.99 USD on a 0.0047 BTC position, above the 1.82 threshold. (5) EV: P(win) 0.40, reward $28.48, risk $13.95, fee $0.68, EV +$2.34. (7) so the with-trend short is the +EV play.'
    with patch.object(
        VectorMemoryService, "trade_count", new_callable=PropertyMock, return_value=8
    ), patch.object(service, "retrieve_similar_experiences", return_value=[insight]):
        prompt = service.get_context_for_prompt("BEARISH", include_rules=False)
    assert "(3) Watch 60694 break toward 58600." in prompt
    assert "EV:" not in prompt
    assert "+EV" not in prompt
    assert " EV " not in prompt
    assert "threshold" not in prompt
