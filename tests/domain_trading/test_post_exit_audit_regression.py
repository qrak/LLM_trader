from __future__ import annotations

import json
from datetime import UTC, datetime
from unittest.mock import MagicMock

import chromadb
import numpy as np
import pytest
from chromadb.config import Settings

from src.trading.brain_exit_profiles import ExitProfileResolver
from src.trading.brain_experience import BrainExperienceRecorder
from src.trading.brain_patterns import TradePatternAnalyzer
from src.trading.data_models import ExitExecutionContext
from src.trading.post_exit_audit import PostExitAuditService
from src.trading.vector_memory import VectorMemoryService
from tests.conftest import make_market_conditions, make_position

START_MS = 1767225600000
HOUR_MS = 3_600_000
EXIT_EPOCH = datetime(2026, 1, 1, 0, 30, tzinfo=UTC).timestamp()


def memory() -> VectorMemoryService:
    client = chromadb.Client(Settings(anonymized_telemetry=False, allow_reset=True, is_persistent=False))
    client.reset()
    return VectorMemoryService(MagicMock(), client, timeframe_minutes=60)


def candle(ts_ms: int, high: float = 101.0, low: float = 99.5) -> list[float]:
    return [float(ts_ms), 100.0, high, low, 100.0, 1.0]


def _store_pending_audit(service: VectorMemoryService, metadata: dict[str, object] | None = None) -> None:
    base: dict[str, object] = {
        "entry_price": 100.0,
        "original_sl": 99.0,
        "original_tp": 102.0,
        "atr_at_entry": 1.0,
        "timeframe_minutes": 60,
        "exit_epoch": EXIT_EPOCH,
        "post_exit_audit_pending": True,
    }
    if metadata:
        base.update(metadata)
    service.store_experience(
        trade_id="trade_regression",
        market_context="ctx",
        outcome="LOSS",
        pnl_pct=-1.0,
        direction="LONG",
        confidence="MEDIUM",
        reasoning="reason",
        symbol="BTC/USDT",
        close_reason="stop_loss",
        metadata=base,
    )


def _trade_metadata(service: VectorMemoryService) -> dict[str, object]:
    return service.get_trade_metadatas()[0]


def _recorder(service: VectorMemoryService) -> BrainExperienceRecorder:
    exit_context = ExitExecutionContext()
    return BrainExperienceRecorder(
        MagicMock(),
        service,
        TradePatternAnalyzer(ExitProfileResolver(exit_context)),
        exit_context,
    )


def test_audit_does_not_fill_gap_with_later_candles() -> None:
    service = memory()
    _store_pending_audit(service)
    audits = PostExitAuditService(MagicMock(), service)
    candles = np.array([
        candle(START_MS + HOUR_MS, 101.0, 98.8),
        candle(START_MS + 2 * HOUR_MS, 103.0, 98.7),
        candle(START_MS + 4 * HOUR_MS, 101.0, 98.9),
        candle(START_MS + 5 * HOUR_MS, 100.0, 99.0),
    ])
    audits.resolve_pending("BTC/USDT", candles)
    meta = _trade_metadata(service)
    assert meta["post_exit_audit_status"] == "insufficient_data"
    assert meta["post_exit_audit_pending"] is False
    assert "post_exit_mfe_r" not in meta


def test_audit_does_not_use_window_after_downtime_truncates_history() -> None:
    service = memory()
    _store_pending_audit(service)
    audits = PostExitAuditService(MagicMock(), service)
    candles = np.array([
        candle(START_MS + 5 * HOUR_MS, 102.5, 98.8),
        candle(START_MS + 6 * HOUR_MS, 102.5, 98.8),
        candle(START_MS + 7 * HOUR_MS, 102.5, 98.8),
        candle(START_MS + 8 * HOUR_MS, 102.5, 98.8),
    ])
    audits.resolve_pending("BTC/USDT", candles)
    meta = _trade_metadata(service)
    assert meta["post_exit_audit_status"] == "insufficient_data"
    assert meta["post_exit_audit_pending"] is False
    assert "post_exit_mfe_r" not in meta


def test_retry_store_preserves_pending_audit_inputs() -> None:
    service = memory()
    _store_pending_audit(service)
    service.store_experience(
        trade_id="trade_regression",
        market_context="ctx",
        outcome="LOSS",
        pnl_pct=-1.0,
        direction="LONG",
        confidence="MEDIUM",
        reasoning="reason",
        symbol="BTC/USDT",
        close_reason="stop_loss",
        metadata={"post_exit_audit_pending": False},
    )
    meta = _trade_metadata(service)
    assert meta["post_exit_audit_pending"] is True
    assert meta["exit_epoch"] == pytest.approx(EXIT_EPOCH)
    candles = np.array([
        candle(START_MS + HOUR_MS * (index + 1), 102.5, 98.8)
        for index in range(4)
    ])
    assert PostExitAuditService(MagicMock(), service).resolve_pending("BTC/USDT", candles) == 1
    assert _trade_metadata(service)["post_exit_audit_status"] == "complete"


def test_retry_preserves_resolved_audit_and_applies_unfinished_feedback() -> None:
    service = memory()
    service.store_semantic_rule(
        "rule_regression_feedback", "rule text", metadata={"rule_type": "best_practice"}
    )
    recorder = _recorder(service)
    position = make_position(
        symbol="BTC/USDT",
        direction="LONG",
        entry_price=100.0,
        stop_loss=99.0,
        take_profit=102.0,
        size=1.0,
        entry_time=datetime(2026, 1, 1, 0, 0, tzinfo=UTC),
        sl_distance_pct=0.01,
        tp_distance_pct=0.02,
        atr_at_entry=1.0,
        initial_stop_loss=99.0,
        initial_take_profit=102.0,
        max_profit_pct=1.0,
        max_drawdown_pct=-1.0,
    )
    conditions = make_market_conditions()
    exit_time = datetime(2026, 1, 1, 0, 30, tzinfo=UTC)
    original_feedback = service.update_rule_validation_feedback

    def fail_feedback(**_kwargs):
        raise RuntimeError("feedback store unavailable")

    service.update_rule_validation_feedback = fail_feedback
    with pytest.raises(RuntimeError):
        recorder.record_closed_trade(
            position=position,
            close_price=99.0,
            close_reason="stop_loss",
            market_conditions=conditions,
            timeframe_minutes=60,
            exit_timestamp=exit_time,
        )
    service.update_rule_validation_feedback = original_feedback

    candles = np.array([
        candle(START_MS + HOUR_MS * (index + 1), 102.5, 98.8)
        for index in range(4)
    ])
    audits = PostExitAuditService(MagicMock(), service)
    assert audits.resolve_pending("BTC/USDT", candles) == 1
    resolved = _trade_metadata(service)
    assert resolved["post_exit_audit_status"] == "complete"
    assert resolved["post_exit_audit_pending"] is False
    assert resolved["post_exit_tp_reached"] is True

    recorder.record_closed_trade(
        position=position,
        close_price=99.0,
        close_reason="stop_loss",
        market_conditions=conditions,
        timeframe_minutes=60,
        exit_timestamp=exit_time,
    )
    retried = _trade_metadata(service)
    assert retried["post_exit_audit_status"] == "complete"
    assert retried["post_exit_audit_pending"] is False
    assert retried["post_exit_tp_reached"] is True
    assert retried["post_exit_mfe_r"] == pytest.approx(2.5)
    rules = service.get_active_rules(n_results=None)
    rule = next(item for item in rules if item["rule_id"] == "rule_regression_feedback")
    assert BrainExperienceRecorder.dedup_id(position) in json.loads(rule["metadata"]["feedback_event_ids"])
