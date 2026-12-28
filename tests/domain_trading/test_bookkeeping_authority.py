

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.managers.persistence_manager import PersistenceManager
from src.trading import executor_reconciliation
from src.trading.data_models import MarketConditions, Position, TradeDecision
from src.trading.executor_reconciliation import (
    ExitRecords,
    position_identity,
)
from src.trading.lifecycle import (
    INTENT_ACTION_CLOSE,
    INTENT_CONFIRMED,
    INTENT_PENDING,
    INTENT_REFUSED,
    INTENT_UNKNOWN,
)
from src.trading.memory import TradingMemoryService
from src.trading.portfolio_risk import PortfolioRiskPolicy
from src.trading.stop_loss_tightening_policy import StopLossTighteningPolicy
from src.trading.trading_strategy import TradingStrategy
from tests.conftest import (
    make_config,
    make_market_conditions,
    make_position,
    mock_brain,
    mock_persistence,
    mock_statistics,
    null_logger,
    verified_market_evidence,
)

ENTRY_TIME = datetime(2026, 9, 21, 8, 12, 0, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def _instant_intent_poll(monkeypatch: pytest.MonkeyPatch) -> None:

    monkeypatch.setattr(executor_reconciliation, "INTENT_CONFIRM_DELAY", 0.0)


def _position(**overrides: Any) -> Position:
    values: dict[str, Any] = {
        "symbol": "BTC/USDT",
        "direction": "LONG",
        "entry_price": 81200.45,
        "stop_loss": 78800.0,
        "take_profit": 84500.0,
        "size": 0.00554,
        "entry_time": ENTRY_TIME,
        "conditions_at_entry": make_market_conditions(),
        "entry_execution_quality": verified_market_evidence(),
    }
    values.update(overrides)
    return make_position(**values)


def _strategy(
    tmp_path: Path,
    position: Position | None = None,
    *,
    persistence: Any = None,
    **config_overrides: Any,
) -> tuple[TradingStrategy, MagicMock, Any]:

    logger = null_logger()
    persistence = persistence or mock_persistence()
    statistics = mock_statistics()
    statistics.get_current_capital.return_value = 10000.0
    brain = mock_brain()
    brain.get_dynamic_thresholds.return_value = {}
    config = make_config(
        **{
            "EXECUTOR_API_ENABLED": True,
            "EXECUTOR_API_URL": "http://127.0.0.1:9199/decision",
            "SL_PROFIT_LOCK_ENABLED": False,
            "BOT_INTENT_JOURNAL_PATH": str(tmp_path / "bot_position_intents.jsonl"),
            **config_overrides,
        }
    )
    strategy = TradingStrategy(
        logger=logger,
        persistence=persistence,
        brain_service=brain,
        statistics_service=statistics,
        memory_service=MagicMock(),
        risk_manager=MagicMock(),
        config=config,
        position_extractor=MagicMock(),
        tightening_policy=StopLossTighteningPolicy(profit_lock_enabled=False),
    )
    if position is not None:
        strategy.current_position = position
    return strategy, logger, persistence


def _exit_record(**overrides: Any) -> dict[str, Any]:

    record: dict[str, Any] = {
        "timestamp": "2026-09-21T09:32:51.956000+00:00",
        "symbol": "BTC/USDT",
        "side": "long",
        "quantity": 0.00554,
        "entry_price": 81200.45,
        "exit_price": 84500.0,
        "exit_reason": "take_profit_filled",
        "protection_order_id": "2012150",
        "source": "reconcile",
        **verified_market_evidence(),
    }
    record.update(overrides)
    return record


def _journal(path: Path, records: list[dict[str, Any]]) -> Path:
    path.write_text("".join(f"{json.dumps(record)}\n" for record in records), encoding="utf-8")
    return path


def _verdicts(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text("".join(f"{json.dumps(row)}\n" for row in rows), encoding="utf-8")
    return path


async def _close_signal(strategy: TradingStrategy) -> Any:

    return await strategy._handle_existing_position(
        signal="CLOSE",
        confidence="HIGH",
        stop_loss=None,
        take_profit=None,
        current_price=84500.0,
        symbol="BTC/USDT",
        reasoning="Take profit reached, closing.",
        market_conditions=MarketConditions(),
        market_price=84500.0,
    )


class TestCloseIntentIsNotAnExecution:
    async def test_close_signal_without_executor_evidence_keeps_the_position(self, tmp_path: Path) -> None:

        position = _position()
        strategy, _, persistence = _strategy(tmp_path, position)
        strategy._executor_has_position = AsyncMock(return_value=True)

        decision = await _close_signal(strategy)

        assert decision is not None and decision.action == "CLOSE"
        assert strategy.current_position is position, "an unconfirmed CLOSE must not erase the position"
        persistence.async_save_position.assert_not_awaited()
        persistence.async_save_trade_decision.assert_not_awaited()
        strategy.statistics_service.recalculate.assert_not_called()

        intent = strategy.position_intents().get_by_order(decision.order_id)
        assert intent is not None and intent.state == INTENT_PENDING
        assert intent.action == INTENT_ACTION_CLOSE

        state = await strategy.resolve_position_intents_after_forward(
            order_id=decision.order_id, delivered=True
        )
        assert state == INTENT_UNKNOWN
        assert strategy.current_position is position
        assert strategy.take_unconfirmed_intent_alert() is not None
        assert persistence.async_save_trade_decision.await_count == 0


    async def test_confirmed_close_books_once_from_the_executor_receipt(self, tmp_path: Path) -> None:

        position = _position()
        strategy, _, persistence = _strategy(
            tmp_path,
            position,
            EXECUTOR_EXIT_PATH=str(_journal(tmp_path / "exits.jsonl", [_exit_record()])),
        )
        strategy._executor_has_position = AsyncMock(return_value=True)
        decision = await _close_signal(strategy)
        _verdicts(
            tmp_path / "verdicts.jsonl",
            [{"order_id": decision.order_id, "verdict": "executed", "reason": ""}],
        )
        strategy.config.EXECUTOR_VERDICT_PATH = str(tmp_path / "verdicts.jsonl")

        state = await strategy.resolve_position_intents_after_forward(
            order_id=decision.order_id, delivered=True
        )

        assert state == INTENT_CONFIRMED
        assert strategy.current_position is None
        persistence.async_save_trade_decision.assert_awaited_once()
        booked = persistence.async_save_trade_decision.await_args.args[0]
        assert booked.action == "CLOSE_LONG"
        assert booked.price == 84500.0, "the booked price is the fill, never the entry/ticker"
        assert strategy.statistics_service.recalculate.call_count == 1

        again = await strategy.resolve_position_intents_after_forward(
            order_id=decision.order_id, delivered=True
        )
        assert again == INTENT_CONFIRMED
        assert persistence.async_save_trade_decision.await_count == 1

    async def test_refused_close_keeps_the_position_and_alerts(self, tmp_path: Path) -> None:

        position = _position()
        strategy, _, persistence = _strategy(
            tmp_path, position, EXECUTOR_EXIT_PATH=str(tmp_path / "missing.jsonl")
        )
        strategy._executor_has_position = AsyncMock(return_value=True)
        decision = await _close_signal(strategy)
        _verdicts(
            tmp_path / "verdicts.jsonl",
            [{"order_id": decision.order_id, "verdict": "blocked", "reason": "safety guard"}],
        )
        strategy.config.EXECUTOR_VERDICT_PATH = str(tmp_path / "verdicts.jsonl")

        state = await strategy.resolve_position_intents_after_forward(
            order_id=decision.order_id, delivered=True
        )

        assert state == "refused"
        assert strategy.current_position is position
        assert persistence.async_save_trade_decision.await_count == 0
        alert = strategy.take_unconfirmed_intent_alert()
        assert alert is not None and "CLOSE" in alert


class TestLocalExitNeverBooksWithoutFillEvidence:
    async def test_local_condition_with_executor_live_requests_and_keeps_the_position(
        self, tmp_path: Path
    ) -> None:

        position = _position()
        strategy, _, persistence = _strategy(tmp_path, position)

        reason = await strategy.check_take_profit(84500.0)

        assert reason is None, "a ticker price must never book a local close"
        assert strategy.current_position is position
        persistence.async_save_trade_decision.assert_not_awaited()
        strategy.statistics_service.recalculate.assert_not_called()

        request = strategy.take_local_exit_request()
        assert request is not None
        assert (request.reason, request.state) == ("take_profit", INTENT_PENDING)
        assert request.order_id is not None
        intent = strategy.position_intents().get(request.intent_key)
        assert intent is not None and intent.action == INTENT_ACTION_CLOSE
        assert intent.state == INTENT_PENDING
        assert intent.payload["source"] == "local_monitor"

        recommendation = strategy.take_pending_local_close_decision()
        assert recommendation is not None and recommendation.action == "CLOSE"
        assert strategy.take_pending_local_close_decision() is None, "one-shot read"
        assert strategy.take_unconfirmed_intent_alert() is not None

    async def test_local_condition_without_integration_books_the_paper_exit(
        self, tmp_path: Path
    ) -> None:

        position = _position()
        strategy, logger, persistence = _strategy(
            tmp_path, position, EXECUTOR_API_ENABLED=False, EXECUTOR_API_URL=""
        )

        reason = await strategy.check_stop_loss(78000.0)

        assert reason == "stop_loss", "paper mode books the exit and reports the reason"
        assert strategy.current_position is None
        assert persistence.async_save_trade_decision.await_count == 1
        booked = persistence.async_save_trade_decision.await_args.args[0]
        assert booked.action == "CLOSE_LONG"
        assert booked.price == pytest.approx(
            78000.0 * (1 - strategy.config.SLIPPAGE_PERCENT)
        )
        assert booked.execution_quality["paper"] is True
        assert booked.fee is not None and booked.fee > 0
        assert persistence.async_save_position.await_args_list[-1].args == (None,)
        strategy.statistics_service.recalculate.assert_called_once()
        assert strategy.take_local_exit_request() is None
        assert strategy.take_state_divergence() is None
        assert not any("NOTHING booked locally" in str(c) for c in logger.critical.call_args_list)


class TestIdempotencyAcrossRepeatsAndRestart:

    async def test_restart_replays_the_journal_without_double_booking(self, tmp_path: Path) -> None:

        position = _position()
        exit_path = _journal(tmp_path / "exits.jsonl", [_exit_record()])
        first_strategy, _, first_persistence = _strategy(
            tmp_path, position, EXECUTOR_EXIT_PATH=str(exit_path)
        )
        assert await first_strategy.book_executor_side_exit(
            position, MarketConditions(), "Executor confirmed flat"
        ) is True
        assert first_persistence.async_save_trade_decision.await_count == 1

        restarted, _, restarted_persistence = _strategy(
            tmp_path, _position(), EXECUTOR_EXIT_PATH=str(exit_path)
        )
        booked_again = await restarted.book_executor_side_exit(
            _position(), MarketConditions(), "Executor confirmed flat"
        )

        assert booked_again is False
        assert restarted_persistence.async_save_trade_decision.await_count == 0
        recalled = restarted.position_intents().get(
            restarted.intent_identity(INTENT_ACTION_CLOSE, position.symbol,
                                      position_id=position_identity(position))
        )
        assert recalled is not None and recalled.state == INTENT_CONFIRMED


class TestPendingExitReportSurvivesRestart:
    async def test_a_booked_exit_report_survives_a_restart(self, tmp_path: Path) -> None:
        position = _position()
        exit_path = _journal(tmp_path / "exits.jsonl", [_exit_record()])
        data_dir = tmp_path / "data"
        strategy, _, _ = _strategy(
            tmp_path,
            position,
            persistence=PersistenceManager(null_logger(), str(data_dir)),
            EXECUTOR_EXIT_PATH=str(exit_path),
        )

        assert await strategy.book_executor_side_exit(
            position, MarketConditions(), "Executor confirmed flat"
        ) is True

        restarted, _, _ = _strategy(
            tmp_path, None, persistence=PersistenceManager(null_logger(), str(data_dir))
        )

        reason = restarted.take_executor_side_exit_reason()
        assert reason is not None and reason.startswith("Executor confirmed flat")
        assert PersistenceManager(null_logger(), str(data_dir)).load_pending_exit_report() == reason

        PersistenceManager(null_logger(), str(data_dir)).clear_pending_exit_report()
        assert PersistenceManager(null_logger(), str(data_dir)).load_pending_exit_report() is None


class TestAnalysisCloseBooksInPaperMode:
    async def test_close_signal_without_integration_books_the_paper_exit(self, tmp_path: Path) -> None:

        position = _position()
        strategy, logger, persistence = _strategy(
            tmp_path, position, EXECUTOR_API_ENABLED=False, EXECUTOR_API_URL=""
        )

        decision = await _close_signal(strategy)

        assert decision is None, "nothing is forwarded to a non-existent executor"
        assert strategy.current_position is None
        assert persistence.async_save_trade_decision.await_count == 1
        booked = persistence.async_save_trade_decision.await_args.args[0]
        assert booked.action == "CLOSE_LONG"
        assert booked.price == pytest.approx(
            84500.0 * (1 - strategy.config.SLIPPAGE_PERCENT)
        )
        assert booked.execution_quality["paper"] is True
        strategy.statistics_service.recalculate.assert_called_once()
        assert strategy.take_local_exit_request() is None
        assert strategy.take_state_divergence() is None
        assert not any("NOTHING booked locally" in str(c) for c in logger.critical.call_args_list)


    async def test_confirmed_close_books_once_at_the_fill_price(self, tmp_path: Path) -> None:

        position = _position()
        strategy, _, persistence = _strategy(
            tmp_path,
            position,
            EXECUTOR_EXIT_PATH=str(_journal(tmp_path / "exits.jsonl", [_exit_record(fees=[0.0])])),
        )
        strategy._executor_has_position = AsyncMock(return_value=True)
        decision = await _close_signal(strategy)
        _verdicts(
            tmp_path / "verdicts.jsonl",
            [{"order_id": decision.order_id, "verdict": "executed", "reason": ""}],
        )
        strategy.config.EXECUTOR_VERDICT_PATH = str(tmp_path / "verdicts.jsonl")

        state = await strategy.resolve_position_intents_after_forward(
            order_id=decision.order_id, delivered=True
        )
        replay = await strategy.resolve_position_intents_after_forward(
            order_id=decision.order_id, delivered=True
        )

        assert state == INTENT_CONFIRMED and replay == INTENT_CONFIRMED
        assert strategy.current_position is None
        persistence.async_save_trade_decision.assert_awaited_once()
        booked = persistence.async_save_trade_decision.await_args.args[0]
        assert booked.action == "CLOSE_LONG"
        assert (booked.price, booked.quantity) == (84500.0, 0.00554)
        assert strategy.statistics_service.recalculate.call_count == 1
        assert booked.fee == 0.0


class TestCommissionIsEvidenceOnly:

    @pytest.mark.parametrize(
        ("fees", "expected_total"),
        [
            pytest.param([0.0], 0.0, id="real-zero-fee-from-the-exchange"),
            pytest.param([0.0, 0.0], 0.0, id="two-fills-both-zero"),
            pytest.param([0.00012, 0.00034], pytest.approx(0.00046), id="two-fills-summed"),
            pytest.param(0.00075, pytest.approx(0.00075), id="scalar-total-fee"),
        ],
    )
    async def test_exit_with_real_fee_data_books_the_actual_fees(
        self, tmp_path: Path, fees: Any, expected_total: Any
    ) -> None:

        position = _position()
        strategy, _, persistence = _strategy(
            tmp_path,
            position,
            EXECUTOR_EXIT_PATH=str(
                _journal(tmp_path / "exits.jsonl", [_exit_record(fees=fees)])
            ),
        )

        assert await strategy.book_executor_side_exit(
            position, MarketConditions(), "Executor confirmed flat"
        ) is True

        decision = persistence.async_save_trade_decision.await_args.args[0]
        assert decision.fee == expected_total
        assert "executor_exit_journal" in decision.reasoning


class TestAProvenExitTeachesTheBrainOnce:
    async def test_a_proven_executor_exit_updates_the_brain_with_its_evidence(self, tmp_path: Path) -> None:
        position = _position()
        strategy, _, persistence = _strategy(
            tmp_path,
            position,
            EXECUTOR_EXIT_PATH=str(
                _journal(
                    tmp_path / "exits.jsonl",
                    [_exit_record(fees=[{"cost": 0.0025, "currency": "USDT"}], protection_version="rev-4")],
                )
            ),
        )
        entry = MagicMock()
        entry.reasoning = "Breakout continuation."
        persistence.get_entry_decision_for_position = MagicMock(return_value=entry)
        post_mortem = MagicMock()
        post_mortem.analyze_closed_trade = AsyncMock(return_value=MagicMock())
        strategy.post_mortem_service = post_mortem
        brain = strategy.brain_service

        assert await strategy.book_executor_side_exit(
            position, MarketConditions(), "Executor confirmed flat"
        ) is True

        post_mortem.analyze_closed_trade.assert_awaited_once()
        assert brain.update_from_closed_trade.call_count == 1
        evidence = brain.update_from_closed_trade.call_args.kwargs["evidence"]
        assert evidence.source == "executor_exit_journal"
        assert evidence.price == pytest.approx(84500.0)
        assert evidence.quantity == pytest.approx(0.00554)
        assert evidence.protection_version == "rev-4"
        decision = persistence.async_save_trade_decision.await_args.args[0]
        assert decision.quantity == pytest.approx(0.00554)
        assert decision.fee == pytest.approx(0.0025)

    async def test_an_unproven_executor_exit_teaches_nothing(self, tmp_path: Path) -> None:

        position = _position()
        strategy, _, persistence = _strategy(
            tmp_path,
            position,
            EXECUTOR_EXIT_PATH=str(_journal(tmp_path / "exits.jsonl", [_exit_record(exit_price=None)])),
        )
        persistence.get_entry_decision_for_position = MagicMock(return_value=MagicMock())
        post_mortem = MagicMock()
        post_mortem.analyze_closed_trade = AsyncMock(return_value=MagicMock())
        strategy.post_mortem_service = post_mortem

        assert await strategy.book_executor_side_exit(
            position, MarketConditions(), "Executor confirmed flat"
        ) is False

        post_mortem.analyze_closed_trade.assert_not_awaited()
        strategy.brain_service.update_from_closed_trade.assert_not_called()
        assert persistence.async_save_trade_decision.await_count == 0


def _receipt(**overrides: Any) -> dict[str, Any]:

    row: dict[str, Any] = {
        "order_id": "order-close-1",
        "timestamp": "2026-09-21T09:32:51.956000+00:00",
        "symbol": "BTC/USDT",
        "signal": "CLOSE",
        "action": "CLOSE",
        "verdict": "executed",
        "reason": "",
        "command_id": "cmd-1",
        "position_id": "pos-1",
        "average_price": 84500.0,
        "filled_quantity": 0.00554,
        "fees": [{"currency": "USDT", "amount": 1.5}],
        "fees_known": True,
        "state": "filled",
        "close_confirmed": True,
        "protection_version": 7,
        **verified_market_evidence(),
        "fill_evidence": "exchange_order_fill",
    }
    row.update(overrides)
    return row


async def test_filled_entry_with_protection_error_is_confirmed_not_refused(
    tmp_path: Path,
) -> None:
    position = _position(symbol="BTC/USDC")
    strategy, _, persistence = _strategy(tmp_path, position)
    order_id = "order-entry-filled"
    intent = strategy.register_position_intent(
        "ENTRY",
        "BTC/USDC",
        order_id=order_id,
        position_id=position_identity(position),
    )
    _verdicts(
        tmp_path / "verdicts.jsonl",
        [{
            "order_id": order_id,
            "verdict": "error",
            "reason": "entry filled but protection unresolved",
            "state": "filled",
            "filled_quantity": 0.00698,
            "average_price": 85987.62,
            "exposure_possible": True,
        }],
    )
    strategy.config.EXECUTOR_VERDICT_PATH = str(tmp_path / "verdicts.jsonl")

    state = await strategy.resolve_position_intents_after_forward(
        order_id=order_id, delivered=True
    )

    assert state == INTENT_CONFIRMED
    assert strategy.current_position is position
    resolved = strategy.position_intents().get(intent.key)
    assert resolved is not None and resolved.state == INTENT_CONFIRMED
    persistence.async_save_position.assert_not_awaited()


class TestReceiptFillEvidenceBooking:
    async def test_books_the_close_from_the_receipt_when_the_journal_is_empty(
        self, tmp_path: Path
    ) -> None:
        position = _position()
        strategy, _, persistence = _strategy(
            tmp_path,
            position,
            EXECUTOR_EXIT_PATH=str(tmp_path / "exits.jsonl"),
        )
        strategy._executor_has_position = AsyncMock(return_value=True)
        decision = await _close_signal(strategy)
        _verdicts(
            tmp_path / "verdicts.jsonl",
            [_receipt(order_id=decision.order_id)],
        )
        strategy.config.EXECUTOR_VERDICT_PATH = str(tmp_path / "verdicts.jsonl")

        state = await strategy.resolve_position_intents_after_forward(
            order_id=decision.order_id, delivered=True
        )

        assert state == INTENT_CONFIRMED
        assert strategy.current_position is None
        persistence.async_save_trade_decision.assert_awaited_once()
        booked = persistence.async_save_trade_decision.await_args.args[0]
        assert booked.action == "CLOSE_LONG"
        assert booked.price == pytest.approx(84500.0), "the fill average from the receipt"
        assert booked.quantity == pytest.approx(0.00554), "the filled amount, not the size"
        assert booked.fee == pytest.approx(1.5)
        assert "executor_receipt_fill" in booked.reasoning
        assert "close_confirmed_by_executor" in booked.reasoning


    async def test_receipt_without_a_fill_price_never_invents_one(self, tmp_path: Path) -> None:

        position = _position()
        strategy, _, persistence = _strategy(
            tmp_path, position, EXECUTOR_EXIT_PATH=str(tmp_path / "exits.jsonl")
        )
        strategy._executor_has_position = AsyncMock(return_value=True)
        decision = await _close_signal(strategy)
        _verdicts(
            tmp_path / "verdicts.jsonl",
            [_receipt(order_id=decision.order_id, average_price=None)],
        )
        strategy.config.EXECUTOR_VERDICT_PATH = str(tmp_path / "verdicts.jsonl")

        state = await strategy.resolve_position_intents_after_forward(
            order_id=decision.order_id, delivered=True
        )

        assert state == INTENT_UNKNOWN
        assert strategy.current_position is position
        assert persistence.async_save_trade_decision.await_count == 0
        assert strategy.take_unconfirmed_intent_alert() is not None
        assert strategy.take_state_divergence() is not None

    async def test_partial_receipt_is_not_a_final_exit(self, tmp_path: Path) -> None:

        position = _position()
        strategy, _, persistence = _strategy(
            tmp_path, position, EXECUTOR_EXIT_PATH=str(tmp_path / "exits.jsonl")
        )
        strategy._executor_has_position = AsyncMock(return_value=True)
        decision = await _close_signal(strategy)
        _verdicts(
            tmp_path / "verdicts.jsonl",
            [_receipt(order_id=decision.order_id, state="partially_filled")],
        )
        strategy.config.EXECUTOR_VERDICT_PATH = str(tmp_path / "verdicts.jsonl")

        state = await strategy.resolve_position_intents_after_forward(
            order_id=decision.order_id, delivered=True
        )

        assert state == INTENT_UNKNOWN
        assert strategy.current_position is position
        assert persistence.async_save_trade_decision.await_count == 0


    async def test_the_exit_journal_wins_when_both_sources_exist(self, tmp_path: Path) -> None:

        position = _position()
        strategy, _, persistence = _strategy(
            tmp_path,
            position,
            EXECUTOR_EXIT_PATH=str(_journal(tmp_path / "exits.jsonl", [_exit_record()])),
        )
        strategy._executor_has_position = AsyncMock(return_value=True)
        decision = await _close_signal(strategy)
        _verdicts(
            tmp_path / "verdicts.jsonl",
            [_receipt(order_id=decision.order_id, average_price=83000.0)],
        )
        strategy.config.EXECUTOR_VERDICT_PATH = str(tmp_path / "verdicts.jsonl")

        await strategy.resolve_position_intents_after_forward(
            order_id=decision.order_id, delivered=True
        )

        booked = persistence.async_save_trade_decision.await_args.args[0]
        assert booked.price == pytest.approx(84500.0), "the journal fill, not the receipt"
        assert "take_profit_filled" in booked.reasoning

    async def test_receipt_proven_close_feeds_one_lesson(self, tmp_path: Path) -> None:

        position = _position()
        strategy, _, persistence = _strategy(
            tmp_path, position, EXECUTOR_EXIT_PATH=str(tmp_path / "exits.jsonl")
        )
        entry = MagicMock()
        entry.reasoning = "Breakout continuation."
        persistence.get_entry_decision_for_position = MagicMock(return_value=entry)
        post_mortem = MagicMock()
        post_mortem.analyze_closed_trade = AsyncMock(return_value=MagicMock())
        strategy.post_mortem_service = post_mortem
        brain = strategy.brain_service
        strategy._executor_has_position = AsyncMock(return_value=True)
        decision = await _close_signal(strategy)
        _verdicts(tmp_path / "verdicts.jsonl", [_receipt(order_id=decision.order_id)])
        strategy.config.EXECUTOR_VERDICT_PATH = str(tmp_path / "verdicts.jsonl")

        await strategy.resolve_position_intents_after_forward(
            order_id=decision.order_id, delivered=True
        )
        await strategy.resolve_position_intents_after_forward(
            order_id=decision.order_id, delivered=True
        )

        post_mortem.analyze_closed_trade.assert_awaited_once()
        assert brain.update_from_closed_trade.call_count == 1
        evidence = brain.update_from_closed_trade.call_args.kwargs["evidence"]
        assert evidence.source == "executor_verdict_journal"
        assert evidence.price == pytest.approx(84500.0)
        assert evidence.quantity == pytest.approx(0.00554)
        assert evidence.identity, "the lesson is deduplicated by a stable event id"


class TestReceiptEvidenceAdapter:
    def test_a_full_receipt_becomes_a_validated_exit_record(self) -> None:
        record, rejection = ExitRecords.from_receipt(_receipt(), symbol="BTC/USDT")

        assert rejection == ""
        assert record is not None
        verified, problem = ExitRecords.verify(record)
        assert problem is None and verified is not None
        assert verified.exit_price == pytest.approx(84500.0)
        assert verified.quantity == pytest.approx(0.00554)
        assert verified.exit_fee == pytest.approx(1.5)
        assert verified.event_id.endswith("receipt:cmd-1"), "stable, replay-safe event id"
        assert record["evidence"] == "executor_receipt_fill"


    @pytest.mark.parametrize(
        ("receipt", "expected"),
        [
            pytest.param(None, "no executor receipt", id="no-receipt"),
            pytest.param({"verdict": "blocked"}, "not 'executed'", id="not-executed"),
            pytest.param(_receipt(signal="UPDATE", action="UPDATE"), "not a CLOSE", id="update"),
            pytest.param(_receipt(state="accepted"), "not fully filled", id="accepted-not-filled"),
            pytest.param(
                _receipt(state="partially_filled"), "not fully filled", id="partial-fill"
            ),
            pytest.param(
                _receipt(close_confirmed=False),
                "did not confirm the close",
                id="close-unconfirmed",
            ),
            pytest.param(_receipt(average_price=None), "average price unknown", id="no-price"),
            pytest.param(_receipt(average_price=0.0), "average price unknown", id="zero-price"),
            pytest.param(
                _receipt(filled_quantity=None), "filled quantity unknown", id="no-quantity"
            ),
            pytest.param(_receipt(filled_quantity=float("nan")), "filled quantity", id="nan"),
        ],
    )
    def test_unusable_receipts_are_refused_with_a_reason(self, receipt: Any, expected: str) -> None:
        record, rejection = ExitRecords.from_receipt(receipt, symbol="BTC/USDT")

        assert record is None
        assert expected in rejection


class TestLateUpdateReceipts:
    def register_update(self, strategy: TradingStrategy, order_id: str = "update-late", **overrides: Any) -> Any:
        position = strategy.current_position
        assert position is not None
        values = {
            "order_id": order_id,
            "position_id": position_identity(position),
            "state": INTENT_UNKNOWN,
            "payload": {
                "old_stop_loss": 78800.0, "old_take_profit": 84500.0,
                "new_stop_loss": 80500.0, "new_take_profit": 85000.0,
            },
        }
        values.update(overrides)
        return strategy.register_position_intent("UPDATE", position.symbol, **values)

    def write_receipt(self, tmp_path: Path, strategy: TradingStrategy, **overrides: Any) -> None:
        position = strategy.current_position
        assert position is not None
        row = {"order_id": "update-late", "symbol": position.symbol, "signal": "UPDATE", "verdict": "executed"}
        row.update(overrides)
        strategy.config.EXECUTOR_VERDICT_PATH = str(_verdicts(tmp_path / "verdicts.jsonl", [row]))

    def test_illegal_intent_transition_is_refused_without_rewriting_the_ledger(self, tmp_path: Path) -> None:
        strategy, _, _ = _strategy(tmp_path, _position())
        intent = self.register_update(strategy, state=INTENT_REFUSED)

        resolved = strategy.confirm_position_intent(intent.key, source="executor_verdict_journal")

        assert resolved is not None
        assert resolved.state == INTENT_REFUSED
        assert strategy.position_intents().get(intent.key).state == INTENT_REFUSED


    async def test_unknown_update_settles_before_next_prompt_and_after_restart(self, tmp_path: Path) -> None:
        strategy, _, persistence = _strategy(tmp_path, _position())
        intent = self.register_update(strategy)
        self.write_receipt(tmp_path, strategy)
        strategy._executor_has_position = AsyncMock(return_value=True)

        await strategy.reconcile_local_position(source="pre_analysis")
        context = strategy.get_position_context(82000.0)

        assert strategy.position_intents().get(intent.key).state == INTENT_CONFIRMED
        assert "state: confirmed" in context
        assert "state: unknown" not in context
        assert "missing-confirmation alerts" in context
        assert "80,500" in context and "85,000" in context
        assert strategy.current_position.stop_loss == 80500.0
        persistence.async_save_position.assert_awaited_once()
        await strategy.reconcile_local_position(source="periodic")
        persistence.async_save_position.assert_awaited_once()
        restarted, _, restarted_persistence = _strategy(tmp_path, strategy.current_position)
        assert "state: confirmed" in restarted.get_position_context(82000.0)
        restarted_persistence.async_save_position.assert_not_awaited()


    @pytest.mark.parametrize("verdict", ["blocked", "error"])
    async def test_late_refusal_restores_and_persists_old_levels(self, tmp_path: Path, verdict: str) -> None:
        strategy, _, persistence = _strategy(tmp_path, _position(stop_loss=80500.0, take_profit=85000.0))
        intent = self.register_update(strategy)
        self.write_receipt(tmp_path, strategy, verdict=verdict, reason="safety refusal")
        strategy._executor_has_position = AsyncMock(return_value=True)

        await strategy.reconcile_local_position()

        assert strategy.position_intents().get(intent.key).state == "refused"
        assert strategy.current_position.stop_loss == 78800.0
        assert strategy.current_position.take_profit == 84500.0
        persistence.async_save_position.assert_awaited_once_with(strategy.current_position)
        assert "state: refused" in strategy.get_position_context(82000.0)
        assert strategy.take_unconfirmed_intent_alert() is not None

    @pytest.mark.parametrize("verdict", ["executed", "blocked", "error"])
    async def test_old_receipt_cannot_replace_newer_update_or_its_prompt(self, tmp_path: Path, verdict: str) -> None:
        position = _position(stop_loss=81000.0, take_profit=86000.0)
        strategy, _, persistence = _strategy(tmp_path, position)
        old = self.register_update(strategy)
        newer = self.register_update(strategy, order_id="update-newer", state=INTENT_CONFIRMED)
        self.write_receipt(tmp_path, strategy, verdict=verdict)
        strategy._executor_has_position = AsyncMock(return_value=True)

        await strategy.reconcile_local_position()

        assert strategy.position_intents().get(old.key).state == (INTENT_CONFIRMED if verdict == "executed" else "refused")
        assert strategy.position_intents().recent(1)[0].key == newer.key
        assert strategy.current_position is position
        persistence.async_save_position.assert_not_awaited()
        assert "state: confirmed" in strategy.get_position_context(82000.0)
        assert "state: refused" not in strategy.get_position_context(82000.0)
        assert strategy.take_unconfirmed_intent_alert() is None

    @pytest.mark.parametrize("foreign", ["trade", "symbol", "executor_position"])
    async def test_foreign_update_receipt_cannot_change_current_trade(self, tmp_path: Path, foreign: str) -> None:
        position = _position()
        strategy, _, persistence = _strategy(tmp_path, position)
        intent = self.register_update(strategy, **({"position_id": "another-trade"} if foreign == "trade" else {}))
        strategy.register_position_intent(
            "ENTRY", position.symbol, order_id="entry-original", position_id=position_identity(position),
            state=INTENT_CONFIRMED, payload={"position_id": "executor-original"},
        )
        self.write_receipt(
            tmp_path, strategy,
            **({"symbol": "ETH/USDT"} if foreign == "symbol" else {"position_id": "executor-foreign"}),
        )
        strategy._executor_has_position = AsyncMock(return_value=True)

        await strategy.reconcile_local_position()

        assert strategy.position_intents().get(intent.key).state == INTENT_UNKNOWN
        assert strategy.current_position is position
        persistence.async_save_position.assert_not_awaited()
        if foreign == "trade":
            assert "state: unknown" not in strategy.get_position_context(82000.0)

    async def test_concurrent_syncs_settle_once(self, tmp_path: Path) -> None:
        strategy, _, persistence = _strategy(tmp_path, _position())
        intent = self.register_update(strategy)
        self.write_receipt(tmp_path, strategy)
        strategy._executor_has_position = AsyncMock(return_value=True)

        await asyncio.gather(strategy.reconcile_local_position(), strategy.reconcile_local_position())

        assert strategy.position_intents().get(intent.key).state == INTENT_CONFIRMED
        persistence.async_save_position.assert_awaited_once()

    async def test_failed_position_save_does_not_confirm_the_intent(self, tmp_path: Path) -> None:
        strategy, _, persistence = _strategy(tmp_path, _position())
        intent = self.register_update(strategy)
        self.write_receipt(tmp_path, strategy)
        persistence.async_save_position.side_effect = OSError("disk unavailable")

        with pytest.raises(OSError, match="disk unavailable"):
            await strategy.resolve_position_intents_after_forward(intent.order_id, True)

        assert strategy.position_intents().get(intent.key).state == INTENT_UNKNOWN

class TestExecutedEntrySettlement:
    @staticmethod
    def setup_entry(tmp_path: Path, signal: str = "SELL", state: str = INTENT_PENDING):
        position = _position(
            symbol="BTC/USDC", direction="SHORT" if signal in {"SELL", "SHORT"} else "LONG",
            entry_price=83881.61, size=0.004414628904734711,
            quote_amount=370.3061800816842, size_pct=0.037,
            stop_loss=84150.0, take_profit=82050.0,
        )
        strategy, logger, _ = _strategy(tmp_path, position)
        persistence = PersistenceManager(logger, str(tmp_path / "data"))
        persistence.save_position(position)
        row_id = persistence.save_trade_decision(TradeDecision(
            timestamp=ENTRY_TIME, symbol=position.symbol, action=signal, confidence="MEDIUM",
            price=position.entry_price, quantity=position.size, fee=None,
            quote_amount=position.quote_amount, position_size=position.size_pct,
            stop_loss=position.stop_loss, take_profit=position.take_profit,
            reasoning="original model thesis",
        ))
        strategy.persistence = persistence
        strategy.memory_service = TradingMemoryService(logger, persistence)
        intent = strategy.register_position_intent(
            "ENTRY", position.symbol, order_id="entry-slippage", position_id=position_identity(position),
            state=state, payload={"entry_history_id": row_id},
        )
        receipt = {
            "order_id": intent.order_id, "symbol": position.symbol, "signal": signal,
            "verdict": "executed", "state": "filled", "position_id": "venue-position",
            **verified_market_evidence(),
            "filled_quantity": 0.00441, "average_price": 83862.62,
            "fill_evidence": "exchange_trade_fills", "fees_known": True,
            "fees": [{"currency": "USDC", "amount": 0.0}], "exposure_possible": True,
        }
        strategy.config.EXECUTOR_VERDICT_PATH = str(tmp_path / "verdicts.jsonl")
        strategy._executor_has_position = AsyncMock(return_value=True)
        return strategy, persistence, intent, receipt

    @pytest.mark.parametrize("signal", ["BUY", "SELL", "LONG", "SHORT"])
    async def test_execution_facts_replace_planned_entry_without_duplicate_rows(self, tmp_path, signal):
        strategy, persistence, intent, receipt = self.setup_entry(tmp_path, signal)
        _verdicts(Path(strategy.config.EXECUTOR_VERDICT_PATH), [receipt])
        assert await strategy.resolve_position_intents_after_forward(intent.order_id, True) == INTENT_CONFIRMED
        position = strategy.current_position
        assert position.entry_price == 83862.62
        assert position.size == 0.00441
        assert position.entry_fee == 0.0
        assert position.quote_amount == pytest.approx(369.8341542)
        assert position.size_pct == pytest.approx(369.8341542 / (370.3061800816842 / 0.037))
        rows = persistence.load_trade_history()
        assert len(rows) == 1
        assert rows[0]["price"] == position.entry_price
        assert rows[0]["quantity"] == position.size
        assert rows[0]["fee"] == 0.0
        assert rows[0]["reasoning"] == "original model thesis"
        assert position.entry_time == ENTRY_TIME
        restarted = PersistenceManager(null_logger(), str(persistence.data_dir))
        assert restarted.load_position().entry_price == position.entry_price
        assert strategy.memory_service.memory.decisions[0].price == position.entry_price

    @pytest.mark.parametrize("state", [INTENT_PENDING, INTENT_UNKNOWN, INTENT_CONFIRMED])
    async def test_independent_sync_recovers_late_or_pre_fix_confirmed_entry(self, tmp_path, state):
        strategy, persistence, intent, receipt = self.setup_entry(tmp_path, state=state)
        _verdicts(Path(strategy.config.EXECUTOR_VERDICT_PATH), [receipt])
        await strategy.reconcile_local_position()
        assert strategy.current_position.entry_price == 83862.62
        assert strategy.position_intents().get(intent.key).state == INTENT_CONFIRMED
        assert len(persistence.load_trade_history()) == 1

    async def test_replayed_fill_does_not_restore_quantity_after_partial_exit(self, tmp_path):
        strategy, persistence, intent, receipt = self.setup_entry(tmp_path)
        _verdicts(Path(strategy.config.EXECUTOR_VERDICT_PATH), [receipt])
        await strategy.resolve_position_intents_after_forward(intent.order_id, True)
        strategy.current_position.size = 0.002
        persistence.save_position(strategy.current_position)
        restarted, _, _ = _strategy(tmp_path, persistence.load_position())
        restarted.persistence = PersistenceManager(null_logger(), str(persistence.data_dir))
        restarted.memory_service = TradingMemoryService(null_logger(), restarted.persistence)
        restarted.config.EXECUTOR_VERDICT_PATH = strategy.config.EXECUTOR_VERDICT_PATH
        restarted._executor_has_position = AsyncMock(return_value=True)
        await restarted.reconcile_local_position()
        assert restarted.current_position.size == 0.002
        assert restarted.persistence.load_position().size == 0.002
        assert len(restarted.persistence.load_trade_history()) == 1

    @pytest.mark.parametrize("field,value", [
        ("order_id", "another-order"), ("symbol", "ETH/USDC"), ("signal", "BUY"),
        ("position_id", "another-venue-position"), ("average_price", None),
        ("average_price", float("nan")), ("average_price", True),
        ("filled_quantity", 0), ("filled_quantity", float("inf")),
        ("fill_evidence", "local_price"),
    ])
    async def test_unrelated_or_invalid_fill_cannot_rewrite_accounting(self, tmp_path, field, value):
        strategy, persistence, intent, receipt = self.setup_entry(tmp_path)
        if field == "position_id":
            strategy.position_intents().record(
                intent.action, intent.symbol, key=intent.key, order_id=intent.order_id,
                position_id=intent.position_id, payload={**intent.payload, "position_id": "venue-position"},
            )
        receipt[field] = value
        _verdicts(Path(strategy.config.EXECUTOR_VERDICT_PATH), [receipt])
        before = persistence.load_trade_history()
        await strategy.reconcile_local_position()
        assert strategy.current_position.entry_price == 83881.61
        assert persistence.load_trade_history() == before

    @pytest.mark.parametrize("fees_known,fees,expected", [
        (False, [], None), (True, [], None),
        (True, [{"currency": "BNB", "amount": 0.001}], None),
        (True, [{"currency": "USDC", "amount": 0.25}], 0.25),
    ])
    async def test_entry_fees_are_actual_quote_fees_or_unknown(self, tmp_path, fees_known, fees, expected):
        strategy, persistence, intent, receipt = self.setup_entry(tmp_path)
        receipt.update(fees_known=fees_known, fees=fees)
        _verdicts(Path(strategy.config.EXECUTOR_VERDICT_PATH), [receipt])
        await strategy.resolve_position_intents_after_forward(intent.order_id, True)
        assert strategy.current_position.entry_fee == expected
        assert persistence.load_trade_history()[0]["fee"] == expected

    async def test_position_write_failure_can_replay_without_duplicate_history(self, tmp_path, monkeypatch):
        strategy, persistence, intent, receipt = self.setup_entry(tmp_path)
        _verdicts(Path(strategy.config.EXECUTOR_VERDICT_PATH), [receipt])
        save = persistence.save_position
        monkeypatch.setattr(persistence, "save_position", MagicMock(side_effect=OSError("disk unavailable")))
        with pytest.raises(OSError, match="disk unavailable"):
            await strategy.resolve_position_intents_after_forward(intent.order_id, True)
        assert strategy.current_position.entry_price == 83881.61
        assert strategy.position_intents().get(intent.key).state == INTENT_PENDING
        monkeypatch.setattr(persistence, "save_position", save)
        await strategy.reconcile_local_position()
        assert strategy.current_position.entry_price == 83862.62
        assert len(persistence.load_trade_history()) == 1

    async def test_concurrent_entry_syncs_settle_once(self, tmp_path):
        strategy, persistence, _, receipt = self.setup_entry(tmp_path)
        _verdicts(Path(strategy.config.EXECUTOR_VERDICT_PATH), [receipt])
        apply = persistence.apply_entry_fill
        persistence.apply_entry_fill = MagicMock(side_effect=apply)
        await asyncio.gather(strategy.reconcile_local_position(), strategy.reconcile_local_position())
        persistence.apply_entry_fill.assert_called_once()
        assert strategy.current_position.entry_price == 83862.62
        assert len(persistence.load_trade_history()) == 1

    @pytest.mark.parametrize("history_rows", [0, 2])
    async def test_missing_or_ambiguous_history_refuses_to_guess(self, tmp_path, history_rows):
        strategy, persistence, intent, receipt = self.setup_entry(tmp_path)
        rows = persistence.load_trade_history()
        if history_rows == 0:
            with sqlite3.connect(persistence.data_dir / "trade_history.db") as conn:
                conn.execute("DELETE FROM trade_history")
        else:
            persistence.sqlite_history.insert(rows[0])
        strategy.position_intents().record(
            intent.action, intent.symbol, key=intent.key, order_id=intent.order_id,
            position_id=intent.position_id, payload={},
        )
        _verdicts(Path(strategy.config.EXECUTOR_VERDICT_PATH), [receipt])
        before = persistence.load_trade_history()
        with pytest.raises(RuntimeError, match="exactly one history row"):
            await strategy.resolve_position_intents_after_forward(intent.order_id, True)
        assert persistence.load_trade_history() == before
        assert strategy.current_position.entry_price == 83881.61
        assert strategy.position_intents().get(intent.key).state == INTENT_PENDING

    async def test_an_unsettled_entry_fill_does_not_block_the_exit_check(self, tmp_path):
        strategy, persistence, intent, receipt = self.setup_entry(tmp_path)
        with sqlite3.connect(persistence.data_dir / "trade_history.db") as conn:
            conn.execute("DELETE FROM trade_history")
        strategy.position_intents().record(
            intent.action, intent.symbol, key=intent.key, order_id=intent.order_id,
            position_id=intent.position_id, payload={},
        )
        _verdicts(Path(strategy.config.EXECUTOR_VERDICT_PATH), [receipt])
        strategy.book_executor_side_exit = AsyncMock(return_value=False)
        strategy._executor_has_position = AsyncMock(return_value=False)

        outcome = await strategy.reconcile_local_position()

        strategy.book_executor_side_exit.assert_awaited_once()
        assert outcome.exit_booked is False
        assert "entry fill could not be settled" in (strategy.take_state_divergence() or "")
        assert strategy.position_intents().get(intent.key).state == INTENT_PENDING

    async def test_history_timestamp_correlates_even_when_initial_save_was_slow(self, tmp_path):
        strategy, persistence, intent, receipt = self.setup_entry(tmp_path)
        history_time = "2026-09-21T08:12:05+00:00"
        with sqlite3.connect(persistence.data_dir / "trade_history.db") as conn:
            conn.execute("UPDATE trade_history SET timestamp = ?", (history_time,))
        strategy.position_intents().record(
            intent.action, intent.symbol, key=intent.key, order_id=intent.order_id,
            position_id=intent.position_id, payload={"entry_history_time": history_time},
        )
        _verdicts(Path(strategy.config.EXECUTOR_VERDICT_PATH), [receipt])
        await strategy.resolve_position_intents_after_forward(intent.order_id, True)
        assert strategy.current_position.entry_price == 83862.62
        assert persistence.load_trade_history()[0]["timestamp"] == history_time

    async def test_actual_partial_entry_is_booked_at_filled_quantity(self, tmp_path):
        strategy, persistence, intent, receipt = self.setup_entry(tmp_path)
        receipt.update(state="partially_filled", filled_quantity=0.0023)
        _verdicts(Path(strategy.config.EXECUTOR_VERDICT_PATH), [receipt])
        await strategy.resolve_position_intents_after_forward(intent.order_id, True)
        assert strategy.current_position.size == 0.0023
        assert persistence.load_trade_history()[0]["quantity"] == 0.0023

    async def test_late_receipt_from_previous_trade_never_changes_new_position(self, tmp_path):
        strategy, persistence, intent, receipt = self.setup_entry(tmp_path)
        _verdicts(Path(strategy.config.EXECUTOR_VERDICT_PATH), [receipt])
        strategy.current_position = _position(symbol="BTC/USDC")
        before = persistence.load_trade_history()
        await strategy.reconcile_local_position()
        assert strategy.current_position.entry_price == 81200.45
        assert persistence.load_trade_history() == before
        assert strategy.position_intents().get(intent.key).state == INTENT_PENDING


class TestConcurrentPositionWrites:
    def test_two_saves_at_the_same_moment_both_succeed(self, tmp_path: Path) -> None:

        persistence = PersistenceManager(null_logger(), str(tmp_path / "data"))
        positions = [
            _position(entry_price=60000.0 + index, stop_loss=59000.0) for index in range(2)
        ]
        barrier = threading.Barrier(2, timeout=10)
        renamed = threading.Event()
        sources: list[str] = []
        real_dump = json.dump
        real_replace = os.replace
        failures: list[BaseException] = []

        def synced_dump(*args: Any, **kwargs: Any) -> Any:
            barrier.wait()
            return real_dump(*args, **kwargs)

        def ordered_replace(src: Any, dst: Any) -> None:
            sources.append(str(src))
            if len(sources) == 2:
                renamed.wait(timeout=10)
            real_replace(src, dst)
            renamed.set()

        def save(position: Position) -> None:
            try:
                persistence.save_position(position, strict=True)
            except BaseException as exc:
                failures.append(exc)

        with (
            patch("src.managers.persistence_manager.json.dump", synced_dump),
            patch("os.replace", ordered_replace),
        ):
            threads = [threading.Thread(target=save, args=(position,)) for position in positions]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=10)

        assert failures == []
        assert len(set(sources)) == 2
        saved = json.loads(persistence.positions_file.read_text(encoding="utf-8"))
        assert saved["entry_price"] in {position.entry_price for position in positions}
        assert saved["stop_loss"] == 59000.0


class TestBoundedHistoryExport:
    def test_the_export_is_bounded_and_stays_oldest_first(self, tmp_path: Path) -> None:

        persistence = PersistenceManager(null_logger(), str(tmp_path / "data"))
        for index in range(5):
            persistence.save_trade_decision(
                TradeDecision(
                    timestamp=ENTRY_TIME + timedelta(minutes=index),
                    symbol="BTC/USDC",
                    action="HOLD",
                    confidence="MEDIUM",
                    price=80000.0 + index,
                    reasoning=f"cycle {index}",
                )
            )

        bounded = persistence.load_trade_history(limit=2)
        complete = persistence.load_trade_history(limit=None)

        assert len(complete) == 5
        assert [row["price"] for row in bounded] == [80003.0, 80004.0]


class TestMarketPrintMetricPersistence:
    async def test_new_excursion_is_persisted_and_survives_reload(self, tmp_path: Path) -> None:
        persistence = PersistenceManager(null_logger(), str(tmp_path / "data"))
        position = _position()
        strategy, _, _ = _strategy(tmp_path, position, persistence=persistence)
        strategy._metrics_debounce_seconds = 0.01

        assert await strategy.record_market_print(84000.0) is True
        await asyncio.sleep(0.05)
        loaded = PersistenceManager(null_logger(), str(tmp_path / "data")).load_position()

        assert loaded is not None
        assert loaded.max_profit_pct == pytest.approx(position.max_profit_pct)
        assert loaded.max_profit_pct > 0

        assert await strategy.record_market_print(84000.0) is False
        assert await strategy.record_market_print(79000.0) is True
        await asyncio.sleep(0.05)
        loaded = PersistenceManager(null_logger(), str(tmp_path / "data")).load_position()
        assert loaded is not None
        assert loaded.max_drawdown_pct == pytest.approx(position.max_drawdown_pct)
        assert loaded.max_drawdown_pct < 0

    async def test_closed_position_before_flush_is_not_persisted(self, tmp_path: Path) -> None:
        persistence = PersistenceManager(null_logger(), str(tmp_path / "data"))
        strategy, _, _ = _strategy(tmp_path, _position(), persistence=persistence)
        strategy._metrics_debounce_seconds = 0.01

        assert await strategy.record_market_print(84000.0) is True
        strategy.current_position = None
        await asyncio.sleep(0.05)

        assert not persistence.positions_file.exists()

    async def test_pending_flush_does_not_drop_a_new_position_extreme(self, tmp_path: Path) -> None:
        persistence = PersistenceManager(null_logger(), str(tmp_path / "data"))
        strategy, _, _ = _strategy(tmp_path, _position(), persistence=persistence)
        strategy._metrics_debounce_seconds = 0.05

        assert await strategy.record_market_print(84000.0) is True
        replacement = _position(
            symbol="ETH/USDT", entry_price=100.0, stop_loss=95.0, take_profit=110.0, size=1.0,
        )
        strategy.current_position = replacement
        assert await strategy.record_market_print(101.0) is True
        await asyncio.sleep(0.2)

        loaded = PersistenceManager(null_logger(), str(tmp_path / "data")).load_position()
        assert loaded is not None and loaded.symbol == "ETH/USDT"
        assert loaded.max_profit_pct == pytest.approx(replacement.max_profit_pct)
        assert loaded.max_profit_pct > 0


class TestAccountGuardAndCapContext:
    def test_current_loss_streak_guard_is_rendered_and_expires(self, tmp_path: Path) -> None:
        strategy, _, _ = _strategy(
            tmp_path, LOSS_STREAK_LIMIT=3, LOSS_STREAK_COOLDOWN_HOURS=4,
        )
        account = MagicMock()
        account.get_allocated_capital.return_value = 0.0
        account.consecutive_losses.return_value = 5
        account.latest_closed_trade_time.return_value = (
            datetime.now(timezone.utc) - timedelta(hours=1)
        )
        strategy.account = account
        strategy.portfolio_risk_policy = PortfolioRiskPolicy()

        context = strategy.get_position_context()

        assert "### Account-wide Loss-Streak Guard (shared account, current)" in context
        assert "State: ACTIVE — 5 consecutive losses (limit 3)" in context
        assert "new entries blocked; HOLD/CLOSE/UPDATE allowed" in context
        assert "latest loss" in context

        account.latest_closed_trade_time.return_value = (
            datetime.now(timezone.utc) - timedelta(hours=5)
        )
        context = strategy.get_position_context()
        assert "State: CLEAR — 5 consecutive losses (limit 3)" in context
        assert "no active cooldown" in context
