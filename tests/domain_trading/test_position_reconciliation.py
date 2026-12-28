

from __future__ import annotations

import asyncio
import json
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.managers.persistence_manager import PersistenceManager
from src.trading.data_models import MarketConditions, TradeDecision
from src.trading.executor_reconciliation import (
    EXECUTOR_TRACKER_EVIDENCE,
    EXECUTOR_VENUE_EVIDENCE,
    ExitRecords,
    LocalPositionReconciliation,
    position_identity,
)
from src.trading.exit_monitor import ExitMonitor
from src.trading.lifecycle import (
    INTENT_ACTION_CLOSE,
    INTENT_ACTION_ENTRY,
    INTENT_CONFIRMED,
    INTENT_PENDING,
    INTENT_REFUSED,
    INTENT_UNKNOWN,
    RECONCILE_DIVERGENCE,
    RECONCILE_EXIT_BOOKED,
    RECONCILE_NO_POSITION,
    RECONCILE_OPEN_EXECUTOR_REPORTED,
    RECONCILE_UNVERIFIED,
    VERIFICATION_PAPER,
    LifecycleProjection,
    PositionPhase,
)
from src.trading.position_status_monitor import (
    DEFAULT_RECONCILE_INTERVAL_SECONDS,
    PositionStatusMonitor,
)
from src.trading.trading_strategy import TradingStrategy
from tests.conftest import (
    make_config,
    make_position,
    mock_brain,
    mock_persistence,
    mock_statistics,
    null_logger,
)

ENTRY_TIME = datetime(2026, 9, 21, 9, 4, 12, tzinfo=timezone.utc)


def _decision(action: str, stop_loss: float | None = None) -> SimpleNamespace:

    return SimpleNamespace(action=action, stop_loss=stop_loss)


def strategy(position: Any = None, **config_overrides: Any) -> tuple[TradingStrategy, MagicMock, MagicMock]:

    config_overrides.setdefault(
        "BOT_INTENT_JOURNAL_PATH",
        str(Path(tempfile.mkdtemp(prefix="w5_intents_")) / "bot_position_intents.jsonl"),
    )
    logger = null_logger()
    persistence = mock_persistence()
    statistics = mock_statistics()
    statistics.get_current_capital.return_value = 10000.0
    brain = mock_brain()
    brain.get_dynamic_thresholds.return_value = {}
    instance = TradingStrategy(
        logger=logger,
        persistence=persistence,
        brain_service=brain,
        statistics_service=statistics,
        memory_service=MagicMock(),
        risk_manager=MagicMock(),
        config=make_config(**config_overrides),
        position_extractor=MagicMock(),
    )
    instance.current_position = position
    return instance, logger, persistence


def position(**overrides: Any) -> Any:

    values: dict[str, Any] = {
        "symbol": "BTC/USDC",
        "direction": "LONG",
        "entry_price": 81200.45,
        "stop_loss": 80550.0,
        "take_profit": 84500.0,
        "size": 0.00554,
        "entry_time": ENTRY_TIME,
        "confidence": "HIGH",
    }
    values.update(overrides)
    return make_position(**values)


def verified_position_payload(subject: Any) -> dict[str, Any]:
    return {
        "open": True,
        "symbol": subject.symbol,
        "side": subject.direction.lower(),
        "quantity": subject.size,
        "entry_price": subject.entry_price,
        "sl_order_id": "2341240",
        "tp_order_id": "2341241",
        "confirmation": {
            "state": "confirmed",
            "confirmed": True,
            "reconcile_status": "verified",
            "protection_status": "active",
            "protection_verified": True,
            "protection_unresolved": False,
            "protection_duplicated": False,
        },
    }


def exit_record(**overrides: Any) -> dict[str, Any]:

    record: dict[str, Any] = {
        "timestamp": "2026-09-21T09:32:51.956000+00:00",
        "symbol": "BTC/USDC",
        "side": "long",
        "quantity": 0.00554,
        "entry_price": 81200.45,
        "exit_price": 84500.0,
        "exit_reason": "take_profit_filled",
        "protection_order_id": "2012150",
        "source": "reconcile",
    }
    record.update(overrides)
    return record


def exit_journal(tmp_path: Path, records: list[dict[str, Any]]) -> Path:

    path = tmp_path / "executor_exits.jsonl"
    path.write_text("".join(f"{json.dumps(record)}\n" for record in records), encoding="utf-8")
    return path


class MonitorStore:
    def __init__(self) -> None:
        self.state: dict[str, Any] = {}
        self.pending_exit_reports_cleared = 0

    async def async_load_position_monitor_state(self) -> dict[str, Any]:
        return dict(self.state)

    async def async_save_position_monitor_state(self, state: dict[str, Any]) -> None:
        self.state = dict(state)

    async def async_clear_position_monitor_state(self) -> None:
        self.state = {}

    def clear_pending_exit_report(self) -> None:
        self.pending_exit_reports_cleared += 1

    def load_trade_history(self) -> list[dict[str, Any]]:
        return []


def monitor_config(**overrides: Any) -> SimpleNamespace:
    values: dict[str, Any] = {
        "STOP_LOSS_TYPE": "soft",
        "STOP_LOSS_CHECK_INTERVAL": "15m",
        "STOP_LOSS_CHECK_INTERVAL_SECONDS": 900,
        "TAKE_PROFIT_TYPE": "soft",
        "TAKE_PROFIT_CHECK_INTERVAL": "15m",
        "TAKE_PROFIT_CHECK_INTERVAL_SECONDS": 900,
        "MAIN_CHANNEL_ID": 123,
        "PAPER_MODE": False,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def monitor(
    *,
    trading_strategy: Any,
    notifier: Any = None,
    state: dict[str, Any] | None = None,
    is_running: Any = None,
    fetch_current_ticker: Any = None,
    interruptible_sleep: Any = None,
    reconcile_position: Any = None,
    reconcile_interval_seconds: float = DEFAULT_RECONCILE_INTERVAL_SECONDS,
) -> tuple[PositionStatusMonitor, MonitorStore]:

    config = monitor_config()
    persistence = MonitorStore()
    persistence.state = dict(state or {})
    instance = PositionStatusMonitor(
        logger=null_logger(),
        config=config,
        persistence=persistence,
        trading_strategy=trading_strategy,
        exit_monitor=ExitMonitor(config, "1h", 3600),
        notifier=notifier,
        active_tasks=set(),
        is_running=is_running or (lambda: False),
        fetch_current_ticker=fetch_current_ticker or AsyncMock(return_value=None),
        interruptible_sleep=interruptible_sleep or AsyncMock(return_value=False),
        get_symbol=lambda: "BTC/USDC",
        manages_exits=lambda: False,
        reconcile_position=reconcile_position,
        reconcile_interval_seconds=reconcile_interval_seconds,
    )
    return instance, persistence


def outcome(state: str, **overrides: Any) -> LocalPositionReconciliation:
    values: dict[str, Any] = {
        "state": state,
        "symbol": "BTC/USDC",
        "checked_at": datetime.now(timezone.utc),
    }
    values.update(overrides)
    return LocalPositionReconciliation(**values)


class TestBookExecutorSideExit:
    async def test_books_the_verified_fill_once(self, tmp_path: Path) -> None:
        subject = position()
        instance, _, persistence = strategy(subject, EXECUTOR_EXIT_PATH=str(exit_journal(tmp_path, [exit_record()])))

        booked = await instance.book_executor_side_exit(subject, MarketConditions(), "Executor confirmed flat")

        assert booked is True
        assert instance.current_position is None
        decision = persistence.async_save_trade_decision.await_args.args[0]
        assert decision.price == 84500.0
        assert "take_profit_filled" in decision.reasoning
        assert "legacy_exit_record" in decision.reasoning

    async def test_late_close_receipt_books_after_initial_unknown(self, tmp_path: Path) -> None:

        subject = position()
        verdict_path = verdict_journal(tmp_path, [])
        instance, _, persistence = strategy(
            subject,
            EXECUTOR_EXIT_PATH=str(exit_journal(tmp_path, [])),
            EXECUTOR_VERDICT_PATH=str(verdict_path),
        )
        intent = instance.register_position_intent(
            "CLOSE", subject.symbol, order_id="close-late",
            position_id=position_identity(subject),
        )
        instance.mark_position_intent_unknown(
            intent.key, source="executor_verdict_journal", detail="no verdict yet",
        )
        assert await instance.book_executor_side_exit(subject, MarketConditions(), "flat") is False
        assert instance.current_position is subject

        verdict_path.write_text(json.dumps({
            "order_id": "close-late", "signal": "CLOSE", "symbol": subject.symbol,
            "verdict": "executed", "state": "filled", "close_confirmed": True,
            "command_id": "close:late", "average_price": 83755.35,
            "filled_quantity": subject.size, "fees_known": True,
            "fees": [{"currency": "USDC", "amount": 0.0}],
            "timestamp": "2026-09-23T16:04:07+00:00",
        }) + "\n", encoding="utf-8")

        instance._executor_has_position = AsyncMock(return_value=False)
        result = await instance.reconcile_local_position(source="periodic")
        assert result.state == RECONCILE_EXIT_BOOKED
        assert result.exit_booked is True
        assert instance.current_position is None
        assert persistence.async_save_trade_decision.await_args.args[0].price == 83755.35
        assert persistence.async_save_trade_decision.await_args.args[0].timestamp == datetime.fromisoformat("2026-09-23T16:04:07+00:00")
        updated = instance.position_intents().get(intent.key)
        assert updated is not None and updated.state == "confirmed"
        assert await instance.book_executor_side_exit(subject, MarketConditions(), "flat") is False
        assert persistence.async_save_trade_decision.await_count == 1


    async def test_second_call_is_idempotent(self, tmp_path: Path) -> None:

        subject = position()
        instance, _, persistence = strategy(subject, EXECUTOR_EXIT_PATH=str(exit_journal(tmp_path, [exit_record()])))

        assert await instance.book_executor_side_exit(subject, MarketConditions(), "flat") is True
        assert await instance.book_executor_side_exit(subject, MarketConditions(), "flat") is False

        assert persistence.async_save_trade_decision.await_count == 1

    @pytest.mark.parametrize(
        "record_overrides",
        [
            pytest.param({"exit_price": None}, id="no-price"),
            pytest.param({"exit_price": "unknown"}, id="garbage-price"),
            pytest.param({"exit_reason": None}, id="no-reason"),
        ],
    )
    async def test_unusable_record_keeps_the_position_and_flags_divergence(
        self, tmp_path: Path, record_overrides: dict[str, Any]
    ) -> None:

        subject = position()
        instance, _, persistence = strategy(
            subject, EXECUTOR_EXIT_PATH=str(exit_journal(tmp_path, [exit_record(**record_overrides)]))
        )

        booked = await instance.book_executor_side_exit(subject, MarketConditions(), "Executor confirmed flat")

        assert booked is False
        assert instance.current_position is subject
        persistence.async_save_trade_decision.assert_not_awaited()
        persistence.async_save_position.assert_not_awaited()
        divergence = instance.take_state_divergence()
        assert divergence is not None
        assert "booking is on hold" in divergence

    async def test_stale_position_object_cannot_book(self, tmp_path: Path) -> None:

        instance, _, persistence = strategy(
            position(entry_time=ENTRY_TIME + timedelta(hours=1)),
            EXECUTOR_EXIT_PATH=str(exit_journal(tmp_path, [exit_record()])),
        )

        assert await instance.book_executor_side_exit(position(), MarketConditions(), "flat") is False

        assert persistence.async_save_trade_decision.await_count == 0


class TestUpdateReceiptAuthority:
    @staticmethod
    def _subject() -> Any:

        return position(entry_price=100.0, stop_loss=100.0, take_profit=110.0)

    @staticmethod
    def _pending(instance: Any, subject: Any, *, order_id: str, old: tuple, new: tuple) -> Any:

        return instance.register_position_intent(
            "UPDATE", subject.symbol, order_id=order_id,
            position_id=position_identity(subject),
            payload={
                "old_stop_loss": old[0], "old_take_profit": old[1],
                "new_stop_loss": new[0], "new_take_profit": new[1],
            },
        )


def verdict_journal(tmp_path: Path, records: list[dict[str, Any]]) -> Path:

    path = tmp_path / "executor_verdicts.jsonl"
    path.write_text("".join(f"{json.dumps(record)}\n" for record in records), encoding="utf-8")
    return path


def pending_entry_journal(
    tmp_path: Path, *, minutes_old: float, order_id: str = "order-phantom"
) -> Path:

    path = tmp_path / "bot_position_intents.jsonl"
    created = (datetime.now(timezone.utc) - timedelta(minutes=minutes_old)).isoformat()
    path.write_text(
        json.dumps(
            {
                "key": f"entry:BTC/USDC:{order_id}",
                "action": "ENTRY",
                "symbol": "BTC/USDC",
                "state": "pending",
                "order_id": order_id,
                "position_id": position_identity(position()),
                "evidence": None,
                "detail": "entry forwarded to the executor — awaiting its receipt",
                "created_at": created,
                "updated_at": created,
                "payload": {},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return path


class TestNeverExecutedEntry:
    async def test_old_unconfirmed_entry_is_rolled_back(self, tmp_path: Path) -> None:
        subject = position()
        instance, _, persistence = strategy(
            subject,
            EXECUTOR_API_ENABLED=True,
            EXECUTOR_EXIT_PATH=str(exit_journal(tmp_path, [])),
            EXECUTOR_VERDICT_PATH=str(verdict_journal(tmp_path, [])),
            BOT_INTENT_JOURNAL_PATH=str(pending_entry_journal(tmp_path, minutes_old=30)),
        )

        booked = await instance.book_executor_side_exit(subject, MarketConditions(), "Executor confirmed flat")

        assert booked is False
        assert instance.current_position is None
        intent = instance.position_intents().get("entry:BTC/USDC:order-phantom")
        assert intent is not None
        assert intent.state == "refused"
        assert intent.evidence == "bot_policy"
        persistence.async_save_position.assert_awaited_once_with(None)
        decision = persistence.async_save_trade_decision.await_args.args[0]
        assert decision.action == "CLOSE"
        assert decision.price == subject.entry_price
        assert decision.reasoning.startswith("PHANTOM ROLLBACK")
        assert "never reached the exchange" in decision.reasoning
        assert decision.execution_quality == {"eligible": False, "reason": "entry never executed"}
        assert instance.take_state_divergence() is None

    async def test_fresh_unconfirmed_entry_keeps_the_position(self, tmp_path: Path) -> None:

        subject = position()
        instance, _, persistence = strategy(
            subject,
            EXECUTOR_API_ENABLED=True,
            EXECUTOR_EXIT_PATH=str(exit_journal(tmp_path, [])),
            EXECUTOR_VERDICT_PATH=str(verdict_journal(tmp_path, [])),
            BOT_INTENT_JOURNAL_PATH=str(pending_entry_journal(tmp_path, minutes_old=1)),
        )

        assert await instance.book_executor_side_exit(subject, MarketConditions(), "flat") is False

        assert instance.current_position is subject
        persistence.async_save_position.assert_not_awaited()
        assert "booking is on hold" in (instance.take_state_divergence() or "")

    async def test_executed_verdict_keeps_the_position(self, tmp_path: Path) -> None:

        subject = position()
        instance, _, _ = strategy(
            subject,
            EXECUTOR_API_ENABLED=True,
            EXECUTOR_EXIT_PATH=str(exit_journal(tmp_path, [])),
            EXECUTOR_VERDICT_PATH=str(
                verdict_journal(
                    tmp_path,
                    [
                        {
                            "order_id": "order-phantom",
                            "verdict": "executed",
                            "reason": "",
                            "timestamp": "2026-09-21T16:05:00",
                            "symbol": "BTC/USDC",
                            "signal": "BUY",
                        }
                    ],
                )
            ),
            BOT_INTENT_JOURNAL_PATH=str(pending_entry_journal(tmp_path, minutes_old=30)),
        )

        assert await instance.book_executor_side_exit(subject, MarketConditions(), "flat") is False

        assert instance.current_position is subject
        assert "booking is on hold" in (instance.take_state_divergence() or "")

    @pytest.mark.parametrize(
        ("verdict", "exposure_possible", "rolled_back"),
        [
            pytest.param("blocked", False, True, id="stale-file-decision-blocked"),
            pytest.param("blocked", True, False, id="blocked-with-exposure-kept"),
            pytest.param("error", False, False, id="error-may-have-placed-kept"),
        ],
    )
    async def test_blocked_verdict_after_undelivered_forward_rolls_back(
        self, tmp_path: Path, verdict: str, exposure_possible: bool, rolled_back: bool
    ) -> None:

        subject = position()
        instance, _, _ = strategy(
            subject,
            EXECUTOR_API_ENABLED=True,
            EXECUTOR_EXIT_PATH=str(exit_journal(tmp_path, [])),
            EXECUTOR_VERDICT_PATH=str(verdict_journal(tmp_path, [{
                "order_id": "order-phantom", "verdict": verdict,
                "reason": "stale decision rejected (expired or older than configured TTL)",
                "timestamp": "2026-09-21T16:05:00", "symbol": "BTC/USDC", "signal": "BUY",
                "exposure_possible": exposure_possible,
            }])),
            BOT_INTENT_JOURNAL_PATH=str(pending_entry_journal(tmp_path, minutes_old=1)),
        )

        assert await instance.book_executor_side_exit(subject, MarketConditions(), "flat") is False

        assert (instance.current_position is None) is rolled_back
        assert (instance.take_state_divergence() is None) is rolled_back

    async def test_missing_verdict_journal_keeps_the_position(self, tmp_path: Path) -> None:

        subject = position()
        instance, _, _ = strategy(
            subject,
            EXECUTOR_API_ENABLED=True,
            EXECUTOR_EXIT_PATH=str(exit_journal(tmp_path, [])),
            EXECUTOR_VERDICT_PATH=str(tmp_path / "absent_verdicts.jsonl"),
            BOT_INTENT_JOURNAL_PATH=str(pending_entry_journal(tmp_path, minutes_old=30)),
        )

        assert await instance.book_executor_side_exit(subject, MarketConditions(), "flat") is False

        assert instance.current_position is subject


class TestEntryFillRiskMetrics:
    @pytest.mark.parametrize(
        ("direction", "signal", "stop", "target", "fill", "expected"),
        [
            ("LONG", "BUY", 90.0, 130.0, 105.0, (15.0 / 105, 25.0 / 105, 25.0 / 15)),
            ("SHORT", "SELL", 110.0, 70.0, 105.0, (5.0 / 105, 35.0 / 105, 7.0)),
            ("SHORT", "SELL", 110.0, 70.0, 110.0, (0.0, 40.0 / 110, 0.0)),
            ("LONG", "BUY", 90.0, 130.0, 140.0, (50.0 / 140, 0.0, 0.0)),
        ],
    )
    async def test_entry_fill_recalculates_risk_without_rewriting_levels_or_plan(
        self, tmp_path: Path, direction: str, signal: str, stop: float, target: float,
        fill: float, expected: tuple[float, float, float],
    ) -> None:
        subject = position(
            direction=direction, entry_price=100.0, stop_loss=stop, take_profit=target,
            sl_distance_pct=0.1, tp_distance_pct=0.3, rr_ratio_at_entry=3.0,
        )
        instance, logger, _ = strategy(subject, BOT_INTENT_JOURNAL_PATH=str(tmp_path / "intents.jsonl"))
        persistence = PersistenceManager(logger, str(tmp_path / "data"))
        instance.persistence = persistence
        plan = {"sl_distance_pct": 0.1, "tp_distance_pct": 0.3, "rr_ratio_at_entry": 3.0}
        row_id = persistence.save_trade_decision(TradeDecision(
            timestamp=subject.entry_time, symbol=subject.symbol, action=signal, confidence="HIGH",
            price=subject.entry_price, stop_loss=stop, take_profit=target, quantity=subject.size,
            reasoning="prefill thesis", indicators_json=plan,
        ))
        intent = instance.register_position_intent(
            INTENT_ACTION_ENTRY, subject.symbol, order_id="fill-risk", position_id=position_identity(subject),
            payload={"entry_history_id": row_id},
        )
        receipt = {
            "order_id": intent.order_id, "symbol": subject.symbol, "signal": signal,
            "state": "filled", "position_id": "venue-position", "fill_evidence": "exchange_trade_fills",
            "average_price": fill, "filled_quantity": subject.size,
        }

        assert await instance._settle_entry_fill(intent, receipt)
        for settled in (instance.current_position, persistence.load_position()):
            assert settled is not None
            assert (settled.entry_price, settled.stop_loss, settled.take_profit) == (fill, stop, target)
            assert (settled.sl_distance_pct, settled.tp_distance_pct, settled.rr_ratio_at_entry) == pytest.approx(expected)
        [row] = persistence.load_trade_history()
        assert (row["price"], row["stop_loss"], row["take_profit"]) == (fill, stop, target)
        assert row["reasoning"] == "prefill thesis"
        assert json.loads(row["indicators_json"]) == plan

        active = instance.current_position
        assert active is not None
        active.stop_loss = 101.0
        active.take_profit = 102.0
        revised_fill = 103.0
        receipt["average_price"] = revised_fill
        assert await instance._settle_entry_fill(intent, receipt)
        active = instance.current_position
        assert active is not None
        assert (active.entry_price, active.stop_loss, active.take_profit) == (revised_fill, 101.0, 102.0)
        risk, reward = (13.0, 27.0) if direction == "LONG" else (7.0, 33.0)
        assert (active.sl_distance_pct, active.tp_distance_pct, active.rr_ratio_at_entry) == pytest.approx(
            (risk / revised_fill, reward / revised_fill, reward / risk),
        )


class TestReconcileLocalPosition:

    async def test_executor_reports_the_position_open_but_never_verified(self) -> None:

        subject = position()
        instance, _, persistence = strategy(
            subject, EXECUTOR_API_ENABLED=True, EXECUTOR_API_URL="http://127.0.0.1:9199/decision"
        )
        instance._executor_has_position = AsyncMock(return_value=True)

        result = await instance.reconcile_local_position(source="pre_analysis")

        assert result.state == RECONCILE_OPEN_EXECUTOR_REPORTED
        assert result.state != "open_verified"
        assert result.exchange_verified_at is None
        assert result.evidence == EXECUTOR_TRACKER_EVIDENCE
        assert "not exchange-verified" in (result.detail or "")
        assert result.source == "pre_analysis"
        assert instance.current_position is subject
        persistence.async_save_trade_decision.assert_not_awaited()

    async def test_executor_venue_confirmation_marks_the_exact_position_verified(self) -> None:
        subject = position()
        instance, _, _ = strategy(
            subject, EXECUTOR_API_ENABLED=True, EXECUTOR_API_URL="http://127.0.0.1:9199/decision"
        )
        payload = verified_position_payload(subject)
        payload["position_id"] = "venue-position"
        detail: dict[str, Any] = {"placed_stop_price": 65300.0}
        payload["confirmation"]["protection_detail"] = detail

        async def reports_open(symbol: str) -> bool | None:
            assert symbol == subject.symbol
            instance._last_executor_position_payload = payload
            return True

        instance._executor_has_position = reports_open
        ledger = instance.position_intents()
        identity = position_identity(subject)
        ledger.record(
            INTENT_ACTION_ENTRY, subject.symbol, key="entry", position_id=identity,
            state=INTENT_CONFIRMED, payload={"position_id": "venue-position"},
        )
        view = {
            "symbol": subject.symbol, "direction": subject.direction,
            "entry_time": subject.entry_time.isoformat(),
            "stop_loss": subject.stop_loss, "take_profit": subject.take_profit,
        }

        result = await instance.reconcile_local_position(source="periodic")

        assert result.state == RECONCILE_OPEN_EXECUTOR_REPORTED
        assert result.exchange_verified_at is not None
        assert result.evidence == EXECUTOR_VENUE_EVIDENCE
        assert result.virtual_take_profit is None
        assert "protection active" in (result.detail or "")
        assert instance.dashboard_venue_stop(view, 60) == 65300.0
        assert instance.dashboard_venue_stop(view, 0) is None
        assert instance.dashboard_venue_stop({**view, "entry_time": "another entry"}, 60) is None
        assert instance.dashboard_venue_stop({**view, "stop_loss": 80123}, 60) is None
        ledger.record("UPDATE", subject.symbol, key="pending-update", position_id=identity)
        assert instance.dashboard_venue_stop(view, 60) is None
        ledger.record("UPDATE", subject.symbol, key="pending-update", position_id=identity, state=INTENT_CONFIRMED)
        assert instance.dashboard_venue_stop(view, 60) is None
        await instance.reconcile_local_position()
        assert instance.dashboard_venue_stop(view, 60) == 65300.0

        for raw_stop in (None, True, float("inf"), "65300", 0):
            detail["placed_stop_price"] = raw_stop
            assert (await instance.reconcile_local_position()).venue_stop_price is None
        detail["placed_stop_price"] = 65300.0
        payload["position_id"] = "another-position"
        assert (await instance.reconcile_local_position()).venue_stop_price is None


    async def test_executor_venue_confirmation_requires_matching_position_facts(self) -> None:
        subject = position()
        instance, _, _ = strategy(
            subject, EXECUTOR_API_ENABLED=True, EXECUTOR_API_URL="http://127.0.0.1:9199/decision"
        )

        async def reports_open(symbol: str) -> bool | None:
            assert symbol == subject.symbol
            payload = verified_position_payload(subject)
            payload["quantity"] = subject.size * 2
            instance._last_executor_position_payload = payload
            return True

        instance._executor_has_position = reports_open

        result = await instance.reconcile_local_position(source="periodic")

        assert result.exchange_verified_at is None
        assert result.evidence == EXECUTOR_TRACKER_EVIDENCE


    async def test_disabled_executor_api_is_local_only_not_executor_reported(self) -> None:

        subject = position()
        instance, _, _ = strategy(subject)
        assert instance._executor_query_available() is False

        result = await instance.reconcile_local_position()

        assert result.state == RECONCILE_UNVERIFIED
        assert result.evidence == "local_only"
        assert "no executor report" in (result.detail or "")
        assert instance.current_position is subject

    async def test_unverifiable_answer_never_clears_the_position(self) -> None:
        subject = position()
        instance, _, persistence = strategy(subject)
        instance._executor_has_position = AsyncMock(return_value=None)

        result = await instance.reconcile_local_position()

        assert result.state == RECONCILE_UNVERIFIED
        assert instance.current_position is subject
        persistence.async_save_position.assert_not_awaited()


    async def test_flat_without_any_exit_record_flags_divergence(self, tmp_path: Path) -> None:
        subject = position()
        instance, _, persistence = strategy(subject, EXECUTOR_EXIT_PATH=str(tmp_path / "missing.jsonl"))
        instance._executor_has_position = AsyncMock(return_value=False)

        result = await instance.reconcile_local_position()

        assert result.state == RECONCILE_DIVERGENCE
        assert instance.current_position is subject
        assert instance.take_state_divergence() is not None
        persistence.async_save_trade_decision.assert_not_awaited()

    async def test_confirmed_exit_is_booked_and_snapshot_invalidated(self, tmp_path: Path) -> None:
        subject = position()
        instance, _, persistence = strategy(subject, EXECUTOR_EXIT_PATH=str(exit_journal(tmp_path, [exit_record()])))
        instance._executor_has_position = AsyncMock(return_value=False)
        before = instance.position_snapshot_token()

        result = await instance.reconcile_local_position(source="periodic")

        assert result.state == RECONCILE_EXIT_BOOKED
        assert result.exit_booked is True
        assert result.exit_event_id is not None
        assert instance.current_position is None
        assert instance.position_snapshot_token() != before
        decision = persistence.async_save_trade_decision.await_args.args[0]
        assert decision.price == 84500.0


    async def test_concurrent_callers_book_the_exit_exactly_once(self, tmp_path: Path) -> None:

        subject = position()
        instance, _, persistence = strategy(subject, EXECUTOR_EXIT_PATH=str(exit_journal(tmp_path, [exit_record()])))
        instance._executor_has_position = AsyncMock(return_value=False)

        results = await asyncio.gather(
            instance.reconcile_local_position(source="pre_analysis"),
            instance.reconcile_local_position(source="periodic"),
        )

        assert persistence.async_save_trade_decision.await_count == 1
        assert instance.current_position is None
        assert results[0].exit_booked or results[1].exit_booked


    async def test_protection_guard_refuses_a_loosening_update(self) -> None:

        instance, _, _ = strategy(position(stop_loss=82400.0))

        assert instance.protection_snapshot() == (82400.0, 84500.0)
        assert instance.protection_loosening_reason(_decision(action="UPDATE", stop_loss=80550.0)) is not None
        assert instance.protection_loosening_reason(_decision(action="UPDATE", stop_loss=83000.0)) is None
        assert instance.protection_loosening_reason(_decision(action="HOLD", stop_loss=80550.0)) is None
        assert instance.protection_loosening_reason(None) is None


class TestMonitorIndependentSync:


    async def test_sync_books_the_exit_without_any_ticker_or_llm(self) -> None:

        subject = position(entry_time=datetime.now(timezone.utc) - timedelta(hours=3))
        strategy_double = MagicMock()
        strategy_double.current_position = subject
        strategy_double.take_executor_side_exit_reason = MagicMock(return_value="Executor confirmed flat: take_profit_filled @ 84500.0")
        notifier = MagicMock()
        notifier.send_position_status = AsyncMock()
        notifier.send_performance_stats = AsyncMock()
        reconcile = AsyncMock(return_value=outcome(RECONCILE_EXIT_BOOKED, exit_booked=True))
        sleeping = {"done": False}

        async def fake_sleep(seconds: float, respect_force_analysis: bool = True) -> bool:
            sleeping["done"] = True
            return False

        def is_running() -> bool:
            return True

        async def dead_ticker() -> dict[str, Any] | None:
            raise RuntimeError("ticker unavailable")

        instance, store = monitor(
            trading_strategy=strategy_double,
            notifier=notifier,
            is_running=is_running,
            fetch_current_ticker=dead_ticker,
            interruptible_sleep=fake_sleep,
            reconcile_position=reconcile,
        )

        await instance._loop()

        assert reconcile.await_count >= 1
        assert notifier.send_performance_stats.await_count == 1
        notifier.send_position_status.assert_not_called()
        strategy_double.take_executor_side_exit_reason.assert_called_once()
        assert store.pending_exit_reports_cleared == 1

    async def test_failed_reconcile_is_unverified_not_flat(self) -> None:
        subject = position()
        strategy_double = SimpleNamespace(current_position=subject)
        reconcile = AsyncMock(side_effect=RuntimeError("executor down"))
        instance, store = monitor(trading_strategy=strategy_double, reconcile_position=reconcile)

        result = await instance.sync_position_state(force=True)

        assert result is None
        assert instance.verification()[0] == "unverified"
        assert store.state == {}


    async def test_no_open_card_after_the_sync_detected_the_final_exit(self) -> None:
        subject = position(entry_time=datetime.now(timezone.utc) - timedelta(hours=3))
        strategy_double = MagicMock()
        strategy_double.current_position = subject
        strategy_double.take_executor_side_exit_reason = MagicMock(return_value="Executor confirmed flat: take_profit_filled @ 84500.0")
        notifier = MagicMock()
        notifier.send_position_status = AsyncMock()
        notifier.send_performance_stats = AsyncMock()

        async def sync() -> LocalPositionReconciliation:
            strategy_double.current_position = None
            return outcome(RECONCILE_EXIT_BOOKED, exit_booked=True)

        state = {"last_status_sent_at": datetime.now(timezone.utc).isoformat()}
        instance, _ = monitor(
            trading_strategy=strategy_double,
            notifier=notifier,
            state=state,
            is_running=lambda: True,
            reconcile_position=AsyncMock(side_effect=sync),
        )

        await instance._loop()

        notifier.send_position_status.assert_not_called()
        assert notifier.send_performance_stats.await_count == 1


def _phase(**overrides: Any) -> PositionPhase:
    values: dict[str, Any] = {
        "has_position": True,
        "intent_action": None,
        "intent_state": None,
        "reconcile_state": None,
        "verification": "unverified",
    }
    values.update(overrides)
    return LifecycleProjection.position_phase(**values)


def test_phantom_close_is_not_counted_as_a_closed_trade():
    from src.trading.data_models import PHANTOM_CLOSE_MARKER
    from src.trading.statistics_calculator import StatisticsCalculator

    entry = {"action": "SELL", "price": 77163.94, "quantity": 0.01,
             "quote_amount": 771.64, "reasoning": "entry", "execution_quality": None}
    marker_only = [
        entry,
        {"action": "CLOSE", "price": 77163.94, "quantity": 0.01,
         "reasoning": f"{PHANTOM_CLOSE_MARKER} — the entry never reached the exchange",
         "execution_quality": None},
    ]
    flagged = [
        entry,
        {"action": "CLOSE", "price": 77163.94, "quantity": 0.01,
         "reasoning": "Position closed: executor blocked the entry.",
         "execution_quality": {"eligible": False, "reason": "entry never executed"}},
    ]

    for history in (marker_only, flagged):
        stats = StatisticsCalculator.calculate_from_history(history, 10000.0)
        assert stats.total_trades == 0
        assert stats.current_capital == 10000.0
