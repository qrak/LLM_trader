import json
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import MagicMock

import chromadb
from chromadb.config import Settings

from scripts.evaluation_report import (
    BrainMarketLoader,
    EvaluationReport,
    MarketInfo,
    RecommendationBuilder,
    ReportMath,
    ShadowEvaluator,
    TradeRecord,
    main,
)
from src.trading.brain_exit_profiles import ExitProfileResolver
from src.trading.brain_experience import BrainExperienceRecorder
from src.trading.brain_patterns import TradePatternAnalyzer
from src.trading.data_models import ExitExecutionContext
from src.trading.stop_loss_tightening_policy import TighteningEvaluation
from src.trading.vector_memory import VectorMemoryService
from tests.conftest import make_market_conditions, make_position

EXIT_CONTEXT = ExitExecutionContext(
    stop_loss_type="hard", stop_loss_check_interval="15m",
    take_profit_type="hard", take_profit_check_interval="15m",
)


def build_store(tmp_path):
    root = tmp_path / "data"
    market_dir = root / "markets" / "market1"
    trading_dir = market_dir / "trading"
    brain_dir = trading_dir / "brain_BTC_USDT_1h"
    brain_dir.mkdir(parents=True)
    (market_dir / "manifest.json").write_text(
        json.dumps({"market": {"pair": "BTC/USDT", "timeframe": "1h", "exchange": "binance", "resolved_provider": "opencode"}}),
        encoding="utf-8",
    )
    client = chromadb.PersistentClient(path=str(brain_dir), settings=Settings(anonymized_telemetry=False))
    memory = VectorMemoryService(MagicMock(), client, timeframe_minutes=60)
    analyzer = TradePatternAnalyzer(ExitProfileResolver(EXIT_CONTEXT))
    recorder = BrainExperienceRecorder(MagicMock(), memory, analyzer, EXIT_CONTEXT)
    return root, client, recorder


def add_rule(client, rule_id, created_at, rule_type="anti_pattern"):
    collection = client.get_or_create_collection("semantic_rules", metadata={"hnsw:space": "cosine"})
    collection.upsert(
        ids=[rule_id],
        embeddings=[[1.0] + [0.0] * 767],
        documents=["synthetic shadow rule"],
        metadatas=[{"created_at": created_at, "rule_type": rule_type, "active": True}],
    )


def trade_position(
    entry_time, *, entry=100.0, stop=95.0, target=110.0, direction="LONG", confidence="MEDIUM",
    mfe=3.0, mae=-1.0, entry_source="model", exit_source="model", exit_reason=None,
    shadow_rule_id=None, policy_version="v1", entry_fee=0.0, initial_stop=None, initial_target=None,
):
    risk = abs(entry - stop) / entry
    reward = abs(target - entry) / entry
    position = make_position(
        symbol="BTC/USDT", direction=direction, confidence=confidence,
        entry_price=entry, stop_loss=stop, take_profit=target, entry_time=entry_time,
        size=1.0, size_pct=0.05, sl_distance_pct=risk, tp_distance_pct=reward,
        rr_ratio_at_entry=reward / risk, max_profit_pct=mfe, max_drawdown_pct=mae,
        entry_fee=entry_fee, policy_version=policy_version, entry_source=entry_source,
        sl_source="model", tp_source="model", exit_source=exit_source,
        exit_reason=exit_reason, shadow_rule_id=shadow_rule_id,
        initial_stop_loss=stop if initial_stop is None else initial_stop,
        initial_take_profit=target if initial_target is None else initial_target,
    )
    return position


def close_trade(recorder, position, close_price, close_reason, exit_source=None):
    if exit_source is not None:
        position.exit_source = exit_source
    details = position.realized_pnl(close_price, exit_fee=0.0)
    return recorder.record_closed_trade(
        position=position, close_price=close_price, close_reason=close_reason,
        market_conditions=make_market_conditions(), timeframe_minutes=60, pnl_details=details,
    )


def test_real_recorder_feeds_report_and_cli_writes_json(tmp_path, capsys):
    root, _client, recorder = build_store(tmp_path)
    first = trade_position(datetime(2026, 9, 17, 0, tzinfo=UTC), confidence="HIGH", mfe=12.0, exit_source="policy")
    second = trade_position(datetime(2026, 9, 18, 0, tzinfo=UTC), mfe=3.0, exit_source="model")
    third = trade_position(
        datetime(2026, 9, 19, 0, tzinfo=UTC), mfe=6.0, mae=-5.0, exit_source="policy",
        initial_stop=95.0, initial_target=110.0,
    )
    fourth = trade_position(
        datetime(2026, 9, 20, 0, tzinfo=UTC), entry=100.0, stop=105.0, target=90.0,
        direction="SHORT", confidence="HIGH", mfe=10.0, exit_source="policy",
    )
    close_trade(recorder, first, 110.0, "take_profit")
    close_trade(recorder, second, 99.0, "analysis_signal", exit_source="model")
    close_trade(recorder, third, 95.0, "stop_loss", exit_source="policy")
    close_trade(recorder, fourth, 90.0, "take_profit", exit_source="policy")
    recorder.track_position_update(
        position=third, old_sl=95.0, old_tp=110.0, new_sl=100.0, new_tp=110.0,
        current_price=106.0, current_pnl_pct=6.0, market_conditions=make_market_conditions(),
        tightening_evaluation=TighteningEvaluation(
            is_tightening=True, price_progress=0.2, base_min_progress=0.15,
            effective_min_progress=0.15, allowed=True, source="config", reason="synthetic",
        ),
        timeframe_minutes=60,
    )
    report = EvaluationReport(BrainMarketLoader.load(root))
    data = report.data()
    assert data["scope"]["trade_experiences"] == 4
    assert data["scope"]["update_experiences"] == 1
    assert data["overall"]["wins"] == 2
    assert data["overall"]["win_rate"] == 0.5
    assert data["overall"]["total_pnl_pct"] == 14.0
    assert data["scope"]["coverage"]["policy_version"] == 4
    assert data["scope"]["coverage"]["pnl_net_pct"] == 4
    assert data["entry_quality"]["mfe_r_ge_1"] == 3
    assert data["entry_quality"]["mae_r_le_minus_1"] == 1
    assert data["tp"]["tp_reached_at_peak"] == 2
    assert data["tp"]["tp_unreached"] == 2
    patterns = {pattern["id"]: pattern for pattern in data["patterns"]}
    assert patterns["voluntary_exit_left_mfe"]["n"] == 1
    assert patterns["voluntary_exit_left_mfe"]["eligible"] == 1
    assert patterns["tp_unreached"]["n"] == 2
    assert patterns["tp_unreached"]["repeated"] is True
    assert patterns["stop_after_profit"]["n"] == 1
    assert patterns["entry_action_direction_mismatch"]["n"] == 0
    assert data["confidence"] [0]["bucket"] == "HIGH"
    assert data["confidence"][0]["win_rate"] == 1.0
    assert data["confidence"][1]["win_rate"] == 0.0
    assert data["confidence_notes"] == []
    assert data["policy"]["updates"]["action_counts"] == {"SL_TRAIL": 1}
    assert data["policy"]["updates"]["policy_source_counts"] == {"config": 1}
    assert data["policy"]["with_updates"]["summary"]["n"] == 1
    assert data["shadow"]["with_shadow"] == 0
    markdown = report.markdown()
    assert "## 7. shadow_rule_id" in markdown
    assert "Brak transakcji z shadow_rule_id" in markdown
    assert "###" not in markdown
    out = tmp_path / "report.json"
    out_md = tmp_path / "report.md"
    assert main(["--root", str(root), "--out", str(out_md), "--json-out", str(out)]) == 0
    assert out.is_file() and out_md.is_file()
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["overall"]["n"] == 4
    capsys.readouterr()


def test_real_recorder_shadow_rule_id_reaches_report_after_later_data_filter(tmp_path):
    root, client, recorder = build_store(tmp_path)
    add_rule(client, "rule_shadow", "2026-09-01T00:00:00+00:00")
    before = trade_position(datetime(2026, 8, 1, tzinfo=UTC), mfe=2.0, shadow_rule_id="rule_shadow")
    loss = trade_position(datetime(2026, 9, 10, tzinfo=UTC), mfe=2.0, shadow_rule_id="rule_shadow")
    gain = trade_position(datetime(2026, 9, 11, tzinfo=UTC), mfe=2.0, shadow_rule_id="rule_shadow")
    close_trade(recorder, before, 97.0, "stop_loss", exit_source="policy")
    close_trade(recorder, loss, 98.0, "stop_loss", exit_source="policy")
    close_trade(recorder, gain, 101.0, "take_profit", exit_source="policy")
    data = EvaluationReport(BrainMarketLoader.load(root)).data()
    assert data["shadow"]["with_shadow"] == 3
    row = data["shadow"]["rules"][0]
    assert row["rule_id"] == "rule_shadow"
    assert row["rule_created_at"].startswith("2026-09-01")
    assert row["n_total"] == 3
    assert row["n_later"] == 2
    assert row["n_before_rule"] == 1
    assert row["with_block_pct"] == 0.0
    assert row["without_block_pct"] == -1.0
    assert row["avoided_losses_pct"] == 2.0
    assert row["missed_gains_pct"] == 1.0
    assert row["net_block_effect_pct"] == 1.0
    assert row["status"] == "insufficient_sample"
    assert row["cost_basis_complete"] is True


def shadow_meta(entry_time, pnl, *, costs_complete=True, shadow="r1"):
    return {
        "outcome": "WIN" if pnl > 0 else "LOSS",
        "pnl_pct": pnl,
        "pnl_net_pct": pnl,
        "pnl_costs_complete": costs_complete,
        "position_entry_timestamp": entry_time.isoformat(),
        "sl_distance_pct": 0.05,
        "tp_distance_pct": 0.10,
        "max_profit_pct": max(pnl, 0.0),
        "max_drawdown_pct": min(pnl, 0.0),
        "direction": "LONG",
        "entry_action": "BUY",
        "entry_confidence": "MEDIUM",
        "exit_reason": "take_profit" if pnl > 0 else "stop_loss",
        "shadow_rule_id": shadow,
    }


def shadow_records(pnls, *, created_at: str | None = "2026-10-01T00:00:00+00:00", costs_complete=True):
    info = MarketInfo(
        market_id="m1", pair="BTC/USDT", timeframe="1h", exchange="binance", provider="opencode",
        database=Path("unused"), rules={"r1": {"created_at": created_at, "rule_type": "anti_pattern"}},
    )
    records = []
    for index, pnl in enumerate(pnls):
        when = datetime(2026, 10, 2, 0, tzinfo=UTC).replace(hour=index % 24)
        meta = shadow_meta(when, pnl, costs_complete=costs_complete)
        records.append(TradeRecord.from_metadata(info, meta, ()))
    return info, records


def test_shadow_block_reports_avoided_losses_missed_gains_ci_and_costs_flag():
    info, records = shadow_records([-2.0, -1.0, -3.0, -4.0, -5.0])
    before_meta = shadow_meta(datetime(2026, 9, 1, tzinfo=UTC), -9.0)
    before = TradeRecord.from_metadata(info, before_meta, ())
    shadow = ShadowEvaluator.build(records + [before])
    row = shadow["rules"][0]
    assert row["n_later"] == 5
    assert row["n_before_rule"] == 1
    assert row["avoided_losses_pct"] == 15.0
    assert row["missed_gains_pct"] == 0.0
    assert row["net_block_effect_pct"] == 15.0
    assert row["net_block_effect_ci95_pct"][0] > 0
    assert row["status"] == "positive"
    data = {
        "shadow": shadow, "patterns": [], "confidence_notes": [],
        "scope": {"cost_rows": [{"costs_complete": True}]},
    }
    recommendations = RecommendationBuilder.build(data)
    assert any("Do rozważenia (obserwacyjnie, bez autoaktywacji)" in item for item in recommendations)
    assert any("Rekomendacje są obserwacyjne" in item for item in recommendations)


def test_shadow_block_with_gains_reports_net_loss_and_incomplete_costs_stop_recommendation():
    _info, records = shadow_records([-2.0, 3.0, -1.0, 2.0, -4.0], costs_complete=True)
    records[0].meta["pnl_costs_complete"] = False
    records[0].costs_complete = False
    shadow = ShadowEvaluator.build(records)
    row = shadow["rules"][0]
    assert row["avoided_losses_pct"] == 7.0
    assert row["missed_gains_pct"] == 5.0
    assert row["net_block_effect_pct"] == 2.0
    assert row["status"] == "costs_incomplete"
    data = {
        "shadow": shadow, "patterns": [], "confidence_notes": [],
        "scope": {"cost_rows": [{"costs_complete": False}]},
    }
    recommendations = RecommendationBuilder.build(data)
    assert any("Wstrzymaj decyzję" in item for item in recommendations)
    assert any("bez autoaktywacji" in item for item in recommendations)


def test_wilson_and_bootstrap_are_deterministic_and_report_uncertainty():
    assert ReportMath.wilson(2, 4) == ReportMath.wilson(2, 4)
    interval = ReportMath.wilson(2, 4)
    assert interval is not None and 0.0 <= interval[0] < 0.5 < interval[1] <= 1.0
    assert ReportMath.wilson(0, 0) is None
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert ReportMath.bootstrap_ci(values, total=True) == ReportMath.bootstrap_ci(values, total=True)
    assert ReportMath.bootstrap_ci([1.0]) is None


def test_shadow_without_rule_created_at_is_not_used_for_recommendation():
    _info, records = shadow_records([-2.0, -1.0, -3.0, -4.0, -5.0], created_at=None)
    shadow = ShadowEvaluator.build(records)
    row = shadow["rules"][0]
    assert row["status"] == "rule_metadata_missing"
    assert row["later_data_verified"] is False
    data = {
        "shadow": shadow, "patterns": [], "confidence_notes": [],
        "scope": {"cost_rows": [{"costs_complete": True}]},
    }
    recommendations = RecommendationBuilder.build(data)
    assert any("nie ma created_at/timestamp" in item for item in recommendations)
