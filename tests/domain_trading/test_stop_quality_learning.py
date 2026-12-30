from __future__ import annotations

from datetime import UTC, datetime, timedelta
from unittest.mock import MagicMock

import chromadb
import numpy as np
import pytest
from chromadb.config import Settings

from src.trading.brain import TradingBrainService
from src.trading.brain_exit_profiles import ExitProfileResolver
from src.trading.brain_patterns import TradePatternAnalyzer
from src.trading.data_models import ExitExecutionContext, MarketSnapshot
from src.trading.executor_reconciliation import ExitRecords
from src.trading.post_exit_audit import PostExitAuditService
from src.trading.stop_quality import StopQualityAnalyzer
from src.trading.vector_memory import VectorMemoryService
from src.utils.prompt_budget import PromptBudgetPolicy
from src.utils.token_counter import TokenCounter
from tests.conftest import make_policy


def memory() -> VectorMemoryService:
    client = chromadb.Client(Settings(anonymized_telemetry=False, allow_reset=True, is_persistent=False))
    client.reset()
    return VectorMemoryService(MagicMock(), client, timeframe_minutes=60)


def candle(ts_ms: int, high: float, low: float) -> list[float]:
    return [float(ts_ms), 100.0, high, low, 100.0, 1.0]


def test_post_exit_audit_records_wider_stop_survival_and_recovery() -> None:
    service = memory()
    exit_epoch = datetime(2026, 1, 1, 0, 30, tzinfo=UTC).timestamp()
    service.store_experience(
        trade_id="trade_audit",
        market_context="context",
        outcome="LOSS",
        pnl_pct=-1.0,
        direction="LONG",
        confidence="MEDIUM",
        reasoning="reason",
        symbol="BTC/USDT",
        close_reason="stop_loss",
        metadata={
            "entry_price": 100.0,
            "original_sl": 99.0,
            "original_tp": 102.0,
            "atr_at_entry": 1.0,
            "timeframe_minutes": 60,
            "exit_epoch": exit_epoch,
            "exit_reason": "stop_loss",
            "direction": "LONG",
            "post_exit_audit_pending": True,
        },
    )
    start_ms = 1767225600000
    candles = np.array([
        candle(start_ms, 101.0, 98.0),
        candle(start_ms + 3600000, 103.0, 98.8),
        candle(start_ms + 7200000, 102.0, 98.7),
        candle(start_ms + 10800000, 101.0, 98.9),
        candle(start_ms + 14400000, 100.0, 99.0),
    ])
    audits = PostExitAuditService(MagicMock(), service)
    assert audits.resolve_pending("BTC/USDT", candles) == 1
    assert service.get_pending_post_exit_audits() == []
    meta = service.get_trade_metadatas()[0]
    assert meta["post_exit_audit_pending"] is False
    assert meta["post_exit_audit_status"] == "complete"
    assert meta["post_exit_tp_reached"] is True
    assert meta["post_exit_wider_stop_tp"] is True
    assert meta["post_exit_mfe_r"] == pytest.approx(3.0)


def test_post_exit_audit_waits_for_the_full_horizon() -> None:
    service = memory()
    exit_epoch = datetime(2026, 1, 1, 0, 30, tzinfo=UTC).timestamp()
    service.store_experience(
        trade_id="trade_wait",
        market_context="context",
        outcome="LOSS",
        pnl_pct=-1.0,
        direction="LONG",
        confidence="MEDIUM",
        reasoning="reason",
        symbol="BTC/USDT",
        close_reason="stop_loss",
        metadata={
            "entry_price": 100.0,
            "original_sl": 99.0,
            "original_tp": 102.0,
            "atr_at_entry": 1.0,
            "timeframe_minutes": 60,
            "exit_epoch": exit_epoch,
            "post_exit_audit_pending": True,
        },
    )
    start_ms = 1767225600000
    candles = np.array([candle(start_ms, 101.0, 98.5), candle(start_ms + 3600000, 101.0, 98.5)])
    audits = PostExitAuditService(MagicMock(), service)
    assert audits.resolve_pending("BTC/USDT", candles) == 0
    assert len(service.get_pending_post_exit_audits()) == 1


def test_post_exit_audit_marks_a_missing_future_candle_as_insufficient_data() -> None:
    service = memory()
    exit_epoch = datetime(2026, 1, 1, 0, 30, tzinfo=UTC).timestamp()
    service.store_experience(
        trade_id="trade_gap",
        market_context="context",
        outcome="LOSS",
        pnl_pct=-1.0,
        direction="LONG",
        confidence="MEDIUM",
        reasoning="reason",
        symbol="BTC/USDT",
        close_reason="stop_loss",
        metadata={
            "entry_price": 100.0,
            "original_sl": 99.0,
            "original_tp": 102.0,
            "atr_at_entry": 1.0,
            "timeframe_minutes": 60,
            "exit_epoch": exit_epoch,
            "post_exit_audit_pending": True,
        },
    )
    start_ms = 1767225600000
    candles = np.array([
        candle(start_ms, 101.0, 98.0),
        candle(start_ms + 3600000, 103.0, 98.8),
        candle(start_ms + 10800000, 101.0, 98.9),
        candle(start_ms + 14400000, 100.0, 99.0),
    ])
    audits = PostExitAuditService(MagicMock(), service)
    assert audits.resolve_pending("BTC/USDT", candles) == 1
    meta = service.get_trade_metadatas()[0]
    assert meta["post_exit_audit_status"] == "insufficient_data"
    assert "post_exit_mfe_r" not in meta
    assert "post_exit_tp_reached" not in meta


def _meta(
    multiple: float,
    outcome: str,
    pnl: float,
    *,
    recovery: bool = False,
    direction: str = "LONG",
    regime: str = "BULLISH",
    volatility: str = "MEDIUM",
    adx: float = 25.0,
    timeframe: int = 60,
    exit_at: datetime | None = None,
    mfe_r: float | None = None,
) -> dict[str, object]:
    meta: dict[str, object] = {
        "outcome": outcome,
        "pnl_pct": pnl,
        "sl_atr_multiple": multiple,
        "stop_modified_before_exit": False,
        "exit_reason": "stop_loss" if outcome == "LOSS" else "take_profit",
        "hold_minutes": 30.0,
        "post_exit_audit_status": "complete",
        "post_exit_tp_reached": recovery,
        "post_exit_wider_stop_tp": recovery,
        "direction": direction,
        "market_regime": regime,
        "volatility_level": volatility,
        "adx_at_entry": adx,
        "timeframe_minutes": timeframe,
    }
    if exit_at is not None:
        meta["exit_timestamp"] = exit_at.isoformat()
        meta["exit_epoch"] = exit_at.timestamp()
    if mfe_r is not None:
        meta["post_exit_mfe_r"] = mfe_r
        meta["sl_distance_pct"] = 0.01
        meta["tp_distance_pct"] = 0.02
    return meta


def _store_stop_trade(
    service: VectorMemoryService,
    trade_id: str,
    multiple: float,
    outcome: str,
    pnl: float,
    *,
    exit_at: datetime,
    recovery: bool = False,
    direction: str = "LONG",
    regime: str = "BULLISH",
    volatility: str = "MEDIUM",
    adx: float = 25.0,
    timeframe: int = 60,
    mfe_r: float | None = None,
) -> None:
    metadata: dict[str, object] = {
        "sl_atr_multiple": multiple,
        "exit_reason": "stop_loss" if outcome == "LOSS" else "take_profit",
        "hold_minutes": 30.0,
        "direction": direction,
        "market_regime": regime,
        "volatility_level": volatility,
        "adx_at_entry": adx,
        "timeframe_minutes": timeframe,
        "exit_timestamp": exit_at.isoformat(),
        "exit_epoch": exit_at.timestamp(),
        "post_exit_audit_status": "complete",
        "post_exit_tp_reached": recovery,
        "post_exit_wider_stop_tp": recovery,
    }
    if mfe_r is not None:
        metadata["post_exit_mfe_r"] = mfe_r
        metadata["sl_distance_pct"] = 0.01
        metadata["tp_distance_pct"] = 0.02
    service.store_experience(
        trade_id=trade_id,
        market_context="ctx",
        outcome=outcome,
        pnl_pct=pnl,
        direction=direction,
        confidence="MEDIUM",
        reasoning="reason",
        symbol="BTC/USDT",
        close_reason="stop_loss" if outcome == "LOSS" else "take_profit",
        metadata=metadata,
    )


def _brain(service: VectorMemoryService) -> TradingBrainService:
    return TradingBrainService(
        MagicMock(),
        MagicMock(),
        service,
        timeframe_minutes=60,
        tightening_policy=make_policy(),
        prompt_budget=PromptBudgetPolicy(TokenCounter(), MagicMock()),
    )


def _long_context_metas(exit_at: datetime | None = None) -> list[dict[str, object]]:
    return [
        _meta(1.05, "WIN", 1.0, exit_at=exit_at),
        *[
            _meta(1.05, "LOSS", -1.0, recovery=index < 4, exit_at=exit_at)
            for index in range(5)
        ],
        *[_meta(1.8, "WIN", 2.0, exit_at=exit_at) for _ in range(4)],
        *[_meta(1.8, "LOSS", -1.0, exit_at=exit_at) for _ in range(2)],
    ]


def test_stop_quality_builds_one_rule_per_declared_context() -> None:
    analyzer = StopQualityAnalyzer(TradePatternAnalyzer(ExitProfileResolver(ExitExecutionContext())))
    exit_at = datetime(2026, 1, 1, 0, 30, tzinfo=UTC)
    long_metas = _long_context_metas(exit_at)
    short_metas = [
        *[
            _meta(1.05, "LOSS", -1.0, direction="SHORT", regime="BEARISH",
                  volatility="LOW", adx=22.0, exit_at=exit_at)
            for _ in range(3)
        ],
        *[
            _meta(1.8, "WIN", 2.0, direction="SHORT", regime="BEARISH",
                  volatility="LOW", adx=22.0, exit_at=exit_at)
            for _ in range(3)
        ],
    ]
    plans = analyzer.build_rules(long_metas + short_metas, 60)
    assert len(plans) == 2
    by_id = {plan["rule_id"]: plan for plan in plans}
    long_plan = by_id["rule_stop_policy_60_long_bullish_medium_high_adx"]
    short_plan = by_id["rule_stop_policy_60_short_bearish_low_med_adx"]
    assert long_plan["metadata"]["rule_type"] == "stop_policy"
    assert long_plan["metadata"]["support_count"] == 12
    assert long_plan["metadata"]["direction"] == "LONG"
    assert long_plan["metadata"]["regime"] == "BULLISH"
    assert long_plan["metadata"]["volatility_level"] == "MEDIUM"
    assert long_plan["metadata"]["adx_bucket"] == "HIGH_ADX"
    assert long_plan["metadata"]["source_timeframe_minutes"] == 60
    assert long_plan["metadata"]["evidence_latest_at"] == exit_at.isoformat()
    assert long_plan["metadata"]["evidence_strength"] in ("weak", "moderate", "strong")
    text = long_plan["text"]
    assert "STOP/TP WIDTH EVIDENCE" in text
    assert "[60m / LONG / BULLISH / MEDIUM vol / HIGH_ADX]" in text
    assert "<1.25 ATR" in text
    assert ">=1.5 ATR" in text
    assert "fast stops" in text
    assert "post-stop TP recovery 4/5" in text
    assert "narrowest bucket <1.25 ATR wins 17% vs wider 67%" in text
    assert "95% CI" in text
    assert short_plan["metadata"]["support_count"] == 6
    assert "[60m / SHORT / BEARISH / LOW vol / MED_ADX]" in short_plan["text"]
    assert "BULLISH" not in short_plan["text"]


def test_stop_quality_requires_two_populated_buckets() -> None:
    analyzer = StopQualityAnalyzer(TradePatternAnalyzer(ExitProfileResolver(ExitExecutionContext())))
    metas = [
        *[_meta(1.05, "LOSS", -1.0) for _ in range(7)],
        _meta(1.8, "WIN", 2.0),
    ]
    assert analyzer.build_rules(metas, 60) == []


def test_tp_evidence_is_independent_of_sl_buckets_and_never_recommends_a_tp() -> None:
    analyzer = StopQualityAnalyzer(TradePatternAnalyzer(ExitProfileResolver(ExitExecutionContext())))
    metas = [
        _meta(1.05, "WIN" if index < 3 else "LOSS", 1.0 if index < 3 else -1.0,
              mfe_r=3.0 if index < 5 else 1.0)
        for index in range(6)
    ]
    plans = analyzer.build_rules(metas, 60)
    assert len(plans) == 1
    plan = plans[0]
    assert plan["metadata"]["tp_audited_trades"] == 6
    assert plan["metadata"]["tp_overshoot_trades"] == 5
    assert plan["metadata"]["evidence_scope"] == "tp_audit"
    text = plan["text"]
    assert "Post-exit MFE exceeded the original TP distance in 5/6 audited trades" in text
    assert "95% CI" in text
    assert "optimal" not in text.lower()
    assert "widen" not in text.lower()
    assert analyzer.build_rules(metas[:4], 60) == []


def test_brain_reflection_stores_contextual_stop_evidence_and_renders_it() -> None:
    service = memory()
    exit_at = datetime.now(UTC)
    for index in range(6):
        _store_stop_trade(
            service, f"tight_{index}", 1.05, "WIN" if index == 0 else "LOSS",
            1.0 if index == 0 else -1.0, exit_at=exit_at, recovery=1 <= index <= 4,
        )
    for index in range(6):
        _store_stop_trade(
            service, f"wide_{index}", 1.8, "WIN" if index < 4 else "LOSS",
            2.0 if index < 4 else -1.0, exit_at=exit_at,
        )
    brain = _brain(service)
    brain.reflection_engine.trigger_stop_reflection()
    active = service.get_active_rules(n_results=None)
    assert [rule["rule_id"] for rule in active] == [
        "rule_stop_policy_60_long_bullish_medium_high_adx"
    ]
    snapshot = MarketSnapshot(
        adx=25.0, trend_direction="BULLISH", choppiness=50.0,
        atr_percentage=1.0, volatility_level="MEDIUM",
    )
    context = brain.get_context(snapshot)
    assert "### Learned Stop/TP Width Evidence:" in context
    assert "STOP/TP WIDTH EVIDENCE" in context
    assert "[60m / LONG / BULLISH / MEDIUM vol / HIGH_ADX]" in context
    assert "STOP_WIDTH" not in context
    for mismatch in (
        MarketSnapshot(adx=25.0, trend_direction="BEARISH", choppiness=50.0,
                       atr_percentage=1.0, volatility_level="MEDIUM"),
        MarketSnapshot(adx=15.0, trend_direction="BULLISH", choppiness=50.0,
                       atr_percentage=1.0, volatility_level="MEDIUM"),
        MarketSnapshot(adx=25.0, trend_direction="BULLISH", choppiness=50.0,
                       atr_percentage=1.0, volatility_level="LOW"),
    ):
        assert "Learned Stop/TP Width Evidence" not in brain.get_context(mismatch)


def test_legacy_global_stop_rule_is_withheld_and_retired() -> None:
    service = memory()
    service.store_semantic_rule(
        "rule_stop_policy",
        "STOP/TP WIDTH EVIDENCE (global legacy): <1.25 ATR loses more",
        {
            "rule_type": "stop_policy",
            "source_pattern": "STOP_WIDTH",
            "support_count": 12,
            "wins": 2,
            "losses": 10,
            "win_rate": 16.7,
            "expectancy_pct": -0.5,
            "evidence_method": "stop_width_buckets",
        },
    )
    brain = _brain(service)
    snapshot = MarketSnapshot(
        adx=25.0, trend_direction="BULLISH", choppiness=50.0,
        atr_percentage=1.0, volatility_level="MEDIUM",
    )
    assert "Learned Stop/TP Width Evidence" not in brain.get_context(snapshot)
    brain.trigger_stop_reflection()
    assert service.get_active_rules(n_results=None) == []
    stored = service._semantic_rules_collection.get(ids=["rule_stop_policy"], include=["metadatas"])
    metadata = stored["metadatas"][0]
    assert metadata["active"] is False
    assert "stop" in str(metadata.get("deactivation_reason") or "").lower()


def test_stop_rule_is_withheld_when_the_store_timeframe_differs() -> None:
    service = memory()
    service.store_semantic_rule(
        "rule_stop_policy_240_long_bullish_medium_high_adx",
        "STOP/TP WIDTH EVIDENCE [240m / LONG / BULLISH / MEDIUM vol / HIGH_ADX]: <1.25 ATR",
        {
            "rule_type": "stop_policy",
            "source_pattern": "STOP_WIDTH|240|LONG|BULLISH|MEDIUM|HIGH_ADX",
            "direction": "LONG",
            "regime": "BULLISH",
            "volatility_level": "MEDIUM",
            "adx_bucket": "HIGH_ADX",
            "source_timeframe_minutes": 240,
            "support_count": 12,
            "wins": 2,
            "losses": 10,
            "win_rate": 16.7,
            "expectancy_pct": -0.5,
            "evidence_method": "stop_width_buckets",
            "evidence_latest_at": datetime.now(UTC).isoformat(),
        },
    )
    brain = _brain(service)
    context = brain.get_context(MarketSnapshot(
        adx=25.0, trend_direction="BULLISH", choppiness=50.0,
        atr_percentage=1.0, volatility_level="MEDIUM",
    ))
    assert "Learned Stop/TP Width Evidence" not in context


def test_stop_reflection_retires_a_rule_when_its_evidence_is_gone() -> None:
    service = memory()
    exit_at = datetime.now(UTC)
    trade_ids: list[str] = []
    for index in range(6):
        trade_id = f"tight_{index}"
        trade_ids.append(trade_id)
        _store_stop_trade(
            service, trade_id, 1.05, "WIN" if index == 0 else "LOSS",
            1.0 if index == 0 else -1.0, exit_at=exit_at, recovery=1 <= index <= 4,
        )
    for index in range(6):
        trade_id = f"wide_{index}"
        trade_ids.append(trade_id)
        _store_stop_trade(
            service, trade_id, 1.8, "WIN" if index < 4 else "LOSS",
            2.0 if index < 4 else -1.0, exit_at=exit_at,
        )
    brain = _brain(service)
    brain.reflection_engine.trigger_stop_reflection()
    active = service.get_active_rules(n_results=None)
    assert len(active) == 1
    service._collection.delete(ids=trade_ids)
    brain.reflection_engine.trigger_stop_reflection()
    assert service.get_active_rules(n_results=None) == []
    assert "Learned Stop/TP Width Evidence" not in brain.get_context(MarketSnapshot(
        adx=25.0, trend_direction="BULLISH", choppiness=50.0,
        atr_percentage=1.0, volatility_level="MEDIUM",
    ))
    for index in range(6):
        _store_stop_trade(
            service, f"tight_{index}", 1.05, "WIN" if index == 0 else "LOSS",
            1.0 if index == 0 else -1.0, exit_at=exit_at, recovery=1 <= index <= 4,
        )
    for index in range(6):
        _store_stop_trade(
            service, f"wide_{index}", 1.8, "WIN" if index < 4 else "LOSS",
            2.0 if index < 4 else -1.0, exit_at=exit_at,
        )
    brain.reflection_engine.trigger_stop_reflection()
    assert [rule["rule_id"] for rule in service.get_active_rules(n_results=None)] == [
        "rule_stop_policy_60_long_bullish_medium_high_adx"
    ]


def test_stop_rule_freshness_tracks_latest_evidence_not_created_at_or_reflection_time() -> None:
    service = memory()
    now = datetime.now(UTC)
    old_exit = now - timedelta(days=40)
    for index in range(6):
        _store_stop_trade(
            service, f"tight_{index}", 1.05, "WIN" if index == 0 else "LOSS",
            1.0 if index == 0 else -1.0, exit_at=old_exit, recovery=1 <= index <= 4,
        )
    for index in range(6):
        _store_stop_trade(
            service, f"wide_{index}", 1.8, "WIN" if index < 4 else "LOSS",
            2.0 if index < 4 else -1.0, exit_at=old_exit,
        )
    brain = _brain(service)
    brain.reflection_engine.trigger_stop_reflection()
    first = service.get_active_rules(n_results=None)[0]["metadata"]
    assert first["evidence_latest_at"] == old_exit.isoformat()
    assert first["freshness_label"] == "legacy"
    created_at = first["created_at"]
    tested_at = first.get("evidence_tested_at")
    brain.reflection_engine.trigger_stop_reflection()
    second = service.get_active_rules(n_results=None)[0]["metadata"]
    assert second["evidence_latest_at"] == old_exit.isoformat()
    assert second["freshness_label"] == "legacy"
    assert second["created_at"] == created_at
    assert second.get("evidence_tested_at") == tested_at
    _store_stop_trade(
        service, "new_tight", 1.05, "LOSS", -1.0, exit_at=now,
    )
    brain.reflection_engine.trigger_stop_reflection()
    third = service.get_active_rules(n_results=None)[0]["metadata"]
    assert third["support_count"] == 13
    assert third["evidence_latest_at"] == now.isoformat()
    assert third["freshness_label"] == "fresh"


def test_periodic_reflection_refreshes_stop_policy_rules(monkeypatch) -> None:
    service = memory()
    brain = _brain(service)
    brain._trade_count = 6
    brain.reflection_engine = MagicMock()
    brain.experience_recorder = MagicMock()
    monkeypatch.setattr(ExitRecords, "is_learnable", staticmethod(lambda _evidence: (True, "")))
    monkeypatch.setattr(ExitRecords, "entry_is_learnable", staticmethod(lambda _pos, _ev: True))
    position = MagicMock()
    position.realized_pnl.return_value = {"pnl_net_pct": 1.0}
    learned = brain.update_from_closed_trade(
        position=position,
        close_price=100.0,
        close_reason="take_profit",
        market_conditions=MagicMock(),
        evidence=None,
    )
    assert learned is True
    brain.reflection_engine.trigger_reflection.assert_called_once()
    brain.reflection_engine.trigger_loss_reflection.assert_called_once()
    brain.reflection_engine.trigger_ai_mistake_reflection.assert_called_once()
    brain.reflection_engine.trigger_stop_reflection.assert_called_once()
    brain.reflection_engine.retire_contradicted_rules.assert_called_once()
