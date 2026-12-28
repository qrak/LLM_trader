

from __future__ import annotations

import asyncio
import dataclasses
import json
import socket
import tempfile
from contextlib import ExitStack
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import chromadb
import httpx
import pytest

from src.managers.persistence_manager import PersistenceManager
from src.trading.data_models import MarketConditions, Position, TradeDecision
from src.trading.executor_handler import ACTIONABLE_SIGNALS, ExecutorHandler
from src.trading.executor_reconciliation import LocalPositionReconciliation, position_identity
from src.trading.lifecycle import (
    INTENT_ACTION_CLOSE,
    INTENT_ACTION_UPDATE,
    INTENT_PENDING,
    INTENT_UNKNOWN,
)
from src.trading.position_extractor import PositionExtractor
from src.trading.stop_loss_tightening_policy import StopLossTighteningPolicy
from src.trading.trading_strategy import TradingStrategy
from src.trading.vector_memory import VectorMemoryService
from tests.conftest import (
    make_config,
    make_market_conditions,
    make_position,
    mock_brain,
    mock_persistence,
    mock_statistics,
    null_logger,
)

EXECUTOR_URL = "http://127.0.0.1:9199/decision"
POSITION_URL = "http://127.0.0.1:9199/position"
FORWARD_PAYLOAD: dict[str, Any] = {"timestamp": "2026-07-23T12:00:00.000000", "symbol": "BTC/USDC", "signal": "BUY"}


def _handler(
    dead_letter_path: str | Path | None = None, **config_overrides: Any
) -> tuple[ExecutorHandler, MagicMock]:

    config = make_config(**{"EXECUTOR_API_ENABLED": True, "EXECUTOR_API_URL": EXECUTOR_URL, **config_overrides})
    persistence = mock_persistence()
    return (
        ExecutorHandler(
            persistence=persistence,
            config=config,
            logger=null_logger(),
            dead_letter_path=dead_letter_path,
        ),
        persistence,
    )


def _decision(**overrides: Any) -> TradeDecision:

    values: dict[str, Any] = {
        "timestamp": datetime(2026, 4, 30, 12, 0, tzinfo=timezone.utc),
        "symbol": "BTC/USDC",
        "action": "BUY",
        "confidence": "HIGH",
        "price": 70000.0,
        "stop_loss": 68000.0,
        "take_profit": 74000.0,
        "quantity": 0.15,
        "reasoning": "Breakout confirmation",
    }
    values.update(overrides)
    return TradeDecision(**values)


def _wire(payload: dict[str, Any]) -> dict[str, Any]:

    return {key: value for key, value in payload.items() if key != "timestamp"}


def _fresh_stamp(seconds_ago: int = 0) -> str:

    return (datetime.now(timezone.utc) - timedelta(seconds=seconds_ago)).isoformat()


def _response(status_code: int, text: str = "executor down") -> MagicMock:

    response = MagicMock()
    response.status_code = status_code
    response.text = text
    return response


def _http_client(status_code: int | None = 200, exc: Exception | None = None) -> MagicMock:

    client = MagicMock()
    client.is_closed = False
    client.aclose = AsyncMock()
    if exc is not None:
        client.post = AsyncMock(side_effect=exc)
    else:
        client.post = AsyncMock(return_value=_response(status_code))
    return client


def _strategy(
    position: Position | None = None,
    tightening_policy: Any = None,
    **config_overrides: Any
) -> tuple[TradingStrategy, MagicMock, MagicMock]:

    logger = null_logger()
    persistence = mock_persistence()
    statistics = mock_statistics()
    statistics.get_current_capital.return_value = 10000.0
    brain = mock_brain()
    brain.get_dynamic_thresholds.return_value = {"rr_borderline_min": 1.5}
    strategy = TradingStrategy(
        logger=logger,
        persistence=persistence,
        brain_service=brain,
        statistics_service=statistics,
        memory_service=MagicMock(),
        risk_manager=MagicMock(),
        config=make_config(
            **{
                "BOT_INTENT_JOURNAL_PATH": str(
                    Path(tempfile.mkdtemp()) / "bot_position_intents.jsonl"
                ),
                **config_overrides,
            }
        ),
        position_extractor=MagicMock(),
        tightening_policy=tightening_policy,
    )
    if position is not None:
        strategy.current_position = position
    return strategy, logger, persistence


def _probe_stub(strategy: TradingStrategy, status_code: int = 200, body: Any = None, exc: Exception | None = None) -> MagicMock:

    client = MagicMock()
    response = _response(status_code)
    response.json.return_value = {} if body is None else body
    client.get = AsyncMock(side_effect=exc) if exc is not None else AsyncMock(return_value=response)
    strategy._get_http_client = MagicMock(return_value=client)
    return client


def _confirm_window(attempts: int, min_false_reports: int | None = None, delay: float = 0.001) -> ExitStack:

    stack = ExitStack()
    stack.enter_context(patch("src.trading.executor_reconciliation.ENTRY_CONFIRM_ATTEMPTS", attempts))
    stack.enter_context(patch("src.trading.executor_reconciliation.ENTRY_CONFIRM_DELAY", delay))
    if min_false_reports is not None:
        stack.enter_context(
            patch("src.trading.executor_reconciliation.ENTRY_CONFIRM_MIN_FALSE_REPORTS", min_false_reports)
        )
    return stack


def _journal(tmp_path: Path, lines: list[str]) -> Path:

    path = tmp_path / "executor_verdicts.jsonl"
    path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
    return path


def _verdict_config(path: Path) -> SimpleNamespace:

    return SimpleNamespace(EXECUTOR_VERDICT_PATH=str(path))


def _store_block(service: VectorMemoryService, **overrides: Any) -> bool:

    values: dict[str, Any] = {
        "guard_type": "rr_minimum",
        "direction": "LONG",
        "confidence": "HIGH",
        "suggested_rr": 1.2,
        "required_rr": 2.0,
        "suggested_sl_pct": 0.03,
        "suggested_tp_pct": 0.04,
        "suggested_sl": 97.0,
        "suggested_tp": 104.0,
        "current_price": 100.0,
        "volatility_level": "MEDIUM",
        "reasoning_snippet": "Test reasoning for LLM feedback",
        "metadata": None,
    }
    values.update(overrides)
    return service.store_blocked_trade(**values)


@pytest.fixture
def blocked_memory() -> VectorMemoryService:

    client = chromadb.Client(
        chromadb.config.Settings(anonymized_telemetry=False, allow_reset=True, is_persistent=False)
    )
    client.reset()
    service = VectorMemoryService(
        logger=null_logger(),
        chroma_client=client,
        timeframe_minutes=240,
    )
    assert service._ensure_initialized() is True
    return service


class TestSignalComesFromTheDecision:
    @staticmethod
    def _open_position_strategy() -> tuple[TradingStrategy, MagicMock]:

        strategy, logger, _ = _strategy(
            position=make_position(
                direction="LONG", entry_price=100.0, stop_loss=95.0, take_profit=110.0
            ),
            tightening_policy=StopLossTighteningPolicy(profit_lock_enabled=False),
        )
        strategy.extractor = PositionExtractor()
        return strategy, logger

    async def test_hold_with_new_levels_reaches_the_executor_as_update(self) -> None:

        strategy, _ = self._open_position_strategy()
        analysis = {
            "signal": "HOLD",
            "confidence": 80,
            "stop_loss": 95.0,
            "take_profit": 115.0,
            "reasoning": "extend the target",
        }

        decision = await strategy.process_analysis(
            {"current_price": 105.0, "analysis": analysis}, "BTC/USDC", market_price=105.0
        )

        assert decision is not None and decision.action == "UPDATE"
        handler, _ = _handler()
        payload = handler._build(analysis, decision, "BTC/USDC")
        assert payload is not None
        assert payload["signal"] == "UPDATE"
        assert (payload["stop_loss"], payload["take_profit"]) == (95.0, 115.0)

    async def test_buy_while_a_position_is_open_is_forwarded_as_update(self) -> None:

        strategy, _ = self._open_position_strategy()
        analysis = {
            "signal": "BUY",
            "confidence": 80,
            "stop_loss": 99.0,
            "take_profit": 110.0,
            "reasoning": "add conviction",
        }

        decision = await strategy.process_analysis(
            {"current_price": 105.0, "analysis": analysis}, "BTC/USDC", market_price=105.0
        )

        assert decision is not None and decision.action == "UPDATE"
        handler, _ = _handler()
        payload = handler._build(analysis, decision, "BTC/USDC")
        assert payload is not None
        assert payload["signal"] == "UPDATE"

    async def test_take_profit_on_the_wrong_side_never_reaches_the_executor(self) -> None:

        strategy, logger = self._open_position_strategy()
        analysis = {
            "signal": "HOLD",
            "confidence": 80,
            "stop_loss": 95.0,
            "take_profit": 90.0,
            "reasoning": "move the target",
        }

        decision = await strategy.process_analysis(
            {"current_price": 105.0, "analysis": analysis}, "BTC/USDC", market_price=105.0
        )

        current = strategy.current_position
        assert decision is None
        assert current is not None and current.take_profit == 110.0
        assert any("REJECTED TP" in str(call) for call in logger.warning.call_args_list)
        assert strategy.position_intents().recent(1)[0].state == "refused"


    async def test_stop_loss_past_the_live_price_never_reaches_the_executor(self) -> None:

        strategy, logger = self._open_position_strategy()
        analysis = {
            "signal": "HOLD",
            "confidence": 80,
            "stop_loss": 108.0,
            "take_profit": 110.0,
            "reasoning": "lock it in",
        }

        decision = await strategy.process_analysis(
            {"current_price": 105.0, "analysis": analysis}, "BTC/USDC", market_price=105.0
        )

        current = strategy.current_position
        assert decision is None
        assert current is not None and current.stop_loss == 95.0
        assert any("REJECTED SL" in str(call) for call in logger.warning.call_args_list)


class TestBreakevenRatchet:
    @staticmethod
    def _ratchet_strategy(**position_overrides: Any) -> tuple[TradingStrategy, MagicMock]:

        strategy, logger, _ = _strategy(
            position=make_position(**position_overrides),
            tightening_policy=StopLossTighteningPolicy(
                breakeven_progress=0.5, profit_lock_enabled=False
            ),
        )
        strategy.extractor = PositionExtractor()
        return strategy, logger

    @staticmethod
    def _hold(reasoning: str = "wait", **levels: Any) -> dict[str, Any]:

        return {
            "current_price": 105.0,
            "analysis": {
                "signal": "HOLD",
                "confidence": 80,
                "stop_loss": levels.get("stop_loss"),
                "take_profit": levels.get("take_profit"),
                "reasoning": reasoning,
            },
        }


    async def test_a_discarded_update_rolls_the_mirror_back_and_refuses_the_intent(self) -> None:

        strategy, _ = self._ratchet_strategy(
            entry_price=100.0, stop_loss=95.0, take_profit=110.0
        )
        strategy.config.EXECUTOR_API_ENABLED = True
        strategy.config.EXECUTOR_API_URL = "http://127.0.0.1:1"
        strategy._executor_has_position = AsyncMock(return_value=True)
        decision = await strategy.process_analysis(
            self._hold(), "BTC/USDC", market_price=105.0
        )
        assert decision is not None
        intent = strategy.position_intents().recent(1)[0]
        assert intent.state == "pending"

        await strategy.revert_unforwarded_update(
            order_id=decision.order_id,
            reason="the protection version changed during the analysis",
        )

        current = strategy.current_position
        assert current is not None and current.stop_loss == 95.0
        refused = strategy.position_intents().get(intent.key)
        assert refused is not None and refused.state == "refused"


class TestDecisionBridge:
    @pytest.mark.parametrize(
        ("forward_outcome", "clear_side_effect", "expected_return", "expected_persist", "expected_clear", "expected_dead_letter"),
        [
            pytest.param(True, None, True, 0, 1, 0, id="http_delivered"),
            pytest.param(False, None, False, 1, 0, 0, id="file_fallback"),
            pytest.param(RuntimeError("network down"), None, False, 1, 0, 1, id="forward_raises"),
            pytest.param(True, RuntimeError("io error"), True, 0, 1, 0, id="stale_file_cleanup_fails"),
        ],
    )
    async def test_handle_outcome_matrix(
        self,
        forward_outcome: Any,
        clear_side_effect: Exception | None,
        expected_return: bool,
        expected_persist: int,
        expected_clear: int,
        expected_dead_letter: int,
    ) -> None:

        handler, persistence = _handler()
        if isinstance(forward_outcome, Exception):
            handler._forward = AsyncMock(side_effect=forward_outcome)
        else:
            handler._forward = AsyncMock(return_value=forward_outcome)
        handler._write_dead_letter = AsyncMock()
        if clear_side_effect is not None:
            persistence.clear_latest_decision.side_effect = clear_side_effect

        result = await handler.handle({"signal": "SELL"}, _decision(action="SELL"), "ETH/USDC")

        expected_wire = {
            "symbol": "ETH/USDC",
            "signal": "SELL",
            "order_type": "market",
            "order_id": None,
            "quantity": 0.15,
            "entry_price": 70000.0,
            "stop_loss": 68000.0,
            "take_profit": 74000.0,
            "reduce_only": False,
            "leverage": 1,
            "confidence": "HIGH",
            "reasoning": "Breakout confirmation",
        }
        payload = handler._forward.await_args.args[0]
        assert _wire(payload) == expected_wire
        assert result is expected_return
        assert persistence.save_latest_decision.call_count == expected_persist
        assert persistence.clear_latest_decision.call_count == expected_clear
        assert handler._write_dead_letter.await_count == expected_dead_letter
        if expected_persist:
            assert persistence.save_latest_decision.call_args.args[0] == payload
        if expected_dead_letter:
            assert handler._write_dead_letter.await_args.args[0] == payload
            handler.logger.error.assert_called_once_with(
                "Executor forward failed after all retries for %s %s — writing to dead-letter",
                "SELL",
                "ETH/USDC",
            )
        if clear_side_effect is not None:
            handler.logger.warning.assert_called_once_with(
                "Failed to clear stale latest_decision.json after successful forward", exc_info=True
            )


class TestForwarding:
    @pytest.mark.parametrize(
        ("config_overrides", "status_code", "expected_return", "expected_level", "expected_log_args"),
        [
            pytest.param({}, 200, True, "debug", ("Executor queued: %s %s", "BUY", "BTC/USDC"), id="queued"),
            pytest.param(
                {},
                503,
                False,
                "warning",
                ("Executor returned %s for %s %s: %s", 503, "BUY", "BTC/USDC", "executor down"),
                id="executor_down",
            ),
            pytest.param(
                {"EXECUTOR_API_URL": ""}, None, False, "warning", ("EXECUTOR_API_ENABLED but EXECUTOR_API_URL is empty",), id="url_missing"
            ),
            pytest.param({"EXECUTOR_API_ENABLED": False}, None, False, None, None, id="disabled"),
        ],
    )
    async def test_forward_contract_matrix(
        self,
        config_overrides: dict[str, Any],
        status_code: int | None,
        expected_return: bool,
        expected_level: str | None,
        expected_log_args: tuple[Any, ...] | None,
        tmp_path: Path,
    ) -> None:

        handler, _ = _handler(
            dead_letter_path=tmp_path / "failed_forwards.jsonl", **config_overrides
        )
        client = _http_client(status_code)
        with patch("src.trading.executor_handler.httpx.AsyncClient", return_value=client):
            result = await handler._forward(dict(FORWARD_PAYLOAD))

        assert result is expected_return
        if status_code is None:
            assert client.post.await_count == 0
        else:
            assert client.post.await_args.args == (EXECUTOR_URL,)
            assert client.post.await_args.kwargs == {"json": FORWARD_PAYLOAD}
        if expected_level is not None:
            logger_double = {
                "info": handler.logger.info,
                "warning": handler.logger.warning,
                "debug": handler.logger.debug,
            }[expected_level]
            assert logger_double.call_args.args == expected_log_args


class TestPositionPersistence:
    def test_position_round_trip_preserves_the_entry_snapshot(self, tmp_path: Path) -> None:

        snapshot = make_market_conditions(
            trend_direction="BULLISH",
            adx=24.78,
            rsi=40.78,
            volatility="LOW",
            atr=451.47,
            atr_percentage=0.71,
            choppiness=62.7,
            mfi=38.0,
            cmf=-0.0559,
            vwap=63120.5,
            fear_greed_index=23,
            is_weekend=True,
            portfolio_pnl_pct=-1.3,
        )
        position = make_position(
            entry_price=63408.99,
            stop_loss=62720.0,
            take_profit=64000.0,
            size=1.0,
            entry_time=datetime(2026, 8, 13, 12, 6, tzinfo=timezone.utc),
            atr_at_entry=451.47,
            atr_percentage_at_entry=0.71,
            stop_loss_type_at_entry="hard",
            stop_loss_check_interval_at_entry="15m",
            take_profit_type_at_entry="soft",
            take_profit_check_interval_at_entry="4h",
            order_book_bias_at_entry="BUY_PRESSURE",
            conditions_at_entry=snapshot,
            regime_profile="aggressive",
        )
        manager = PersistenceManager(null_logger(), data_dir=str(tmp_path))
        manager.save_position(position)
        loaded = PersistenceManager(null_logger(), data_dir=str(tmp_path)).load_position()

        assert loaded.regime_profile == "aggressive"
        assert manager.validate_loaded_position() == []
        assert loaded.entry_price == 63408.99
        assert loaded.entry_time == position.entry_time
        assert loaded.size == 1.0
        assert loaded.atr_at_entry == 451.47
        assert loaded.atr_percentage_at_entry == 0.71
        assert loaded.stop_loss_type_at_entry == "hard"
        assert loaded.stop_loss_check_interval_at_entry == "15m"
        assert loaded.take_profit_type_at_entry == "soft"
        assert loaded.take_profit_check_interval_at_entry == "4h"
        assert loaded.order_book_bias_at_entry == "BUY_PRESSURE"
        assert loaded.conditions_at_entry.trend_direction == "BULLISH"
        assert loaded.conditions_at_entry.adx == 24.78
        assert loaded.conditions_at_entry.choppiness == 62.7
        assert loaded.conditions_at_entry.mfi == 38.0
        assert loaded.conditions_at_entry.cmf == -0.0559
        assert loaded.conditions_at_entry.vwap == 63120.5
        assert loaded.conditions_at_entry.fear_greed_index == 23
        assert loaded.conditions_at_entry.is_weekend is True
        assert loaded.conditions_at_entry.portfolio_pnl_pct == -1.3
        assert manager.validate_loaded_position() == []


class TestExecutorHandshake:


    @pytest.mark.parametrize(
        ("signal", "position_overrides", "stop_loss", "take_profit", "probe", "expected_action", "expected_sl", "expected_tp", "expected_save", "executor_enabled"),
        [
            pytest.param("CLOSE", {"stop_loss": 40000.0, "take_profit": 60000.0}, None, None, "real", None, None, None, "paper_close", False, id="close_signal_without_executor_books_the_paper_exit"),
            pytest.param("CLOSE_LONG", {"stop_loss": 40000.0, "take_profit": 60000.0}, None, None, "real", None, None, None, "paper_close", False, id="close_long_signal_without_executor_books_the_paper_exit"),
            pytest.param("CLOSE", {"stop_loss": 40000.0, "take_profit": 60000.0}, None, None, True, "CLOSE", 40000.0, 60000.0, "pending_close", True, id="close_signal_with_executor_requests_only"),
            pytest.param("UPDATE", {"stop_loss": 40000.0, "take_profit": 60000.0}, 39000.0, 60000.0, "real", "UPDATE", 39000.0, 60000.0, "position", False, id="update_has_no_time_gate"),
            pytest.param("UPDATE", {"stop_loss": 40000.0, "take_profit": 60000.0}, 39000.0, 60000.0, "real", "UPDATE", 39000.0, 60000.0, "position", False, id="update_sl_applied"),
            pytest.param("UPDATE", {"stop_loss": 40000.0, "take_profit": 60000.0}, 40000.0, 61000.0, "real", "UPDATE", 40000.0, 61000.0, "position", False, id="update_tp_applied"),
            pytest.param("CLOSE", {"stop_loss": 40000.0, "take_profit": 60000.0}, None, None, False, None, 40000.0, 60000.0, "kept", True, id="close_keeps_position_when_executor_flat"),
            pytest.param("UPDATE", {"stop_loss": 40000.0, "take_profit": 60000.0}, 39000.0, 60000.0, False, None, 40000.0, 60000.0, "kept", True, id="update_keeps_position_when_executor_flat"),
            pytest.param("CLOSE", {"stop_loss": 40000.0, "take_profit": 60000.0}, None, None, None, None, 40000.0, 60000.0, "absent", True, id="close_skipped_when_unverifiable"),
            pytest.param("UPDATE", {"stop_loss": 40000.0, "take_profit": 60000.0}, 39000.0, 60000.0, None, None, 40000.0, 60000.0, "absent", True, id="update_skipped_when_unverifiable"),
        ],
    )
    async def test_existing_position_signal_matrix(
        self,
        signal: str,
        position_overrides: dict[str, Any],
        stop_loss: float | None,
        take_profit: float | None,
        probe: Any,
        expected_action: str | None,
        expected_sl: float | None,
        expected_tp: float | None,
        expected_save: str,
        executor_enabled: bool,
        tmp_path: Path,
    ) -> None:

        position = make_position(**position_overrides)
        strategy, _, persistence = _strategy(
            position,
            EXECUTOR_EXIT_PATH=str(tmp_path / "executor_exits.jsonl"),
            EXECUTOR_API_ENABLED=executor_enabled,
        )
        if probe != "real":
            strategy._executor_has_position = AsyncMock(return_value=probe)

        result = await strategy._handle_existing_position(
            signal=signal,
            confidence="MEDIUM",
            stop_loss=stop_loss,
            take_profit=take_profit,
            current_price=50500.0,
            symbol="BTC/USDC",
            reasoning="Signal reasoning",
            market_conditions=MarketConditions(),
            market_price=50600.0 if expected_save == "paper_close" else None,
        )

        if expected_action is None:
            assert result is None
        else:
            assert result.action == expected_action
            assert result.symbol == "BTC/USDC"
            assert result.confidence == "MEDIUM"
            assert result.price == 50500.0
        if expected_sl is None:
            assert strategy.current_position is None
        else:
            assert strategy.current_position.stop_loss == expected_sl
            assert strategy.current_position.take_profit == expected_tp
        if expected_save == "none":
            assert persistence.async_save_position.await_args_list[-1].args == (None,)
        elif expected_save == "kept":
            assert persistence.async_save_position.await_count == 0
            assert persistence.async_save_trade_decision.await_count == 0
            assert strategy.take_state_divergence() is not None
        elif expected_save == "position":
            assert persistence.async_save_position.await_count == 1
            assert persistence.async_save_position.await_args.args[0].stop_loss == stop_loss
        elif expected_save == "paper_close":
            assert persistence.async_save_position.await_args_list[-1].args == (None,)
            assert persistence.async_save_trade_decision.await_count == 1
            booked = persistence.async_save_trade_decision.await_args.args[0]
            assert booked.action == "CLOSE_LONG"
            assert booked.price == pytest.approx(
                50600.0 * (1 - strategy.config.SLIPPAGE_PERCENT)
            )
            assert booked.execution_quality["paper"] is True
            assert strategy.take_paper_analysis_exit_reason() == "analysis_signal"
            assert strategy.take_paper_analysis_exit_reason() is None
            assert strategy.statistics_service.recalculate.call_count == 1
            assert strategy.take_state_divergence() is None
            assert strategy.take_local_exit_request() is None
        elif expected_save == "pending_close":
            assert persistence.async_save_position.await_count == 0
            assert persistence.async_save_trade_decision.await_count == 0
            assert strategy.statistics_service.recalculate.call_count == 0
            intent = strategy.position_intents().get_by_order(result.order_id)
            assert intent is not None and intent.action == INTENT_ACTION_CLOSE
            assert intent.state == INTENT_PENDING
            assert strategy.take_local_exit_request() is None
        else:
            assert persistence.async_save_position.await_count == 0


class TestEntryConfirmation:
    @pytest.mark.parametrize(
        ("probe_values", "attempts", "min_false_reports", "expected", "expected_polls", "expected_warning"),
        [
            pytest.param([True], 10, 6, True, 1, None, id="executor_confirms"),
            pytest.param([False, False, False, False, True], 10, 6, True, 5, None, id="slow_executor_keeps_polling"),
            pytest.param([False], 2, 2, False, 2, "entry was likely blocked", id="stable_false_rolls_back"),
            pytest.param([False], 10, 6, False, 6, "entry was likely blocked", id="true_block_after_false_streak"),
            pytest.param([False], 3, 6, True, 3, "keeping local position (fail-open)", id="window_shorter_than_false_floor_fails_open"),
            pytest.param([None], 2, None, True, 2, "keeping local position (fail-open)", id="unverifiable_fails_open"),
            pytest.param([None, None, True], 5, None, True, 3, None, id="transient_errors_then_confirmed"),
        ],
    )
    async def test_confirm_entry_poll_matrix(
        self,
        probe_values: list[Any],
        attempts: int,
        min_false_reports: int | None,
        expected: bool,
        expected_polls: int,
        expected_warning: str | None,
    ) -> None:

        strategy, logger, _ = _strategy(make_position())
        strategy._executor_has_position = AsyncMock(side_effect=probe_values * attempts)

        with _confirm_window(attempts, min_false_reports):
            result = await strategy.confirm_entry_with_executor("BTC/USDC")

        assert result is expected
        assert strategy._executor_has_position.await_count == expected_polls
        if expected_warning is None:
            assert logger.warning.call_args_list == []
        else:
            assert expected_warning in logger.warning.call_args.args[0]


class TestEntryRollback:
    @pytest.mark.parametrize(
        ("has_position", "delivered", "probe", "verdict", "expected_kept", "expected_close_row"),
        [
            pytest.param(False, True, False, None, False, False, id="without_position"),
            pytest.param(True, False, False, None, True, False, id="forward_undelivered"),
            pytest.param(True, True, True, None, True, False, id="probe_confirms_position"),
            pytest.param(True, True, False, None, False, True, id="probe_reports_flat"),
            pytest.param(True, True, None, "blocked", False, True, id="verdict_blocked"),
            pytest.param(True, True, None, "executed", True, False, id="verdict_executed"),
        ],
    )
    async def test_rollback_matrix(
        self,
        tmp_path: Path,
        has_position: bool,
        delivered: bool,
        probe: bool | None,
        verdict: str | None,
        expected_kept: bool,
        expected_close_row: bool,
    ) -> None:

        position = make_position(size_pct=0.05, quote_amount=500.0)
        strategy, logger, persistence = _strategy(position if has_position else None)
        order_id = None
        if verdict is not None:
            order_id = "order-abc"
            strategy.config = _verdict_config(
                _journal(tmp_path, [json.dumps({"order_id": order_id, "verdict": verdict, "reason": "reported"})])
            )
        if probe is not None:
            strategy._executor_has_position = AsyncMock(return_value=probe)

        with _confirm_window(2, 2):
            await strategy.rollback_blocked_entry("BTC/USDC", forward_delivered=delivered, order_id=order_id)

        if expected_kept:
            assert strategy.current_position is position
            assert persistence.async_save_position.await_count == 0
            assert persistence.async_save_trade_decision.await_count == 0
        elif has_position:
            assert strategy.current_position is None
            assert persistence.async_save_position.await_args.args == (None,)
        else:
            assert strategy.current_position is None
            assert persistence.async_save_position.await_count == 0
            assert persistence.async_save_trade_decision.await_count == 0
        if probe is not None and not delivered:
            assert strategy._executor_has_position.await_count == 0
        if expected_close_row:
            decision = persistence.async_save_trade_decision.await_args.args[0]
            assert decision.action == "CLOSE"
            assert decision.symbol == position.symbol
            assert decision.confidence == position.confidence
            assert decision.quantity == position.size
            assert decision.price == position.entry_price
            assert decision.fee == 0.0
            assert decision.position_size == position.size_pct
            assert decision.quote_amount == position.quote_amount
            assert decision.stop_loss == position.stop_loss
            assert decision.take_profit == position.take_profit
            assert "blocked" in decision.reasoning.lower()
            assert position.entry_time.isoformat() in decision.reasoning
            assert any("rolled back local phantom" in call.args[0] for call in logger.warning.call_args_list)


class TestExecutorSideExitBooking:
    ENTRY_TIME = datetime(2026, 9, 20, 12, 4, 12, tzinfo=timezone.utc)

    def _position(self, **overrides: Any) -> Position:
        values: dict[str, Any] = {
            "symbol": "BTC/USDC",
            "entry_price": 80445.95,
            "stop_loss": 78800.0,
            "take_profit": 83750.0,
            "size": 0.005220896763603389,
            "entry_time": self.ENTRY_TIME,
        }
        values.update(overrides)
        return make_position(**values)

    def _entry(self, **overrides: Any) -> dict[str, Any]:

        entry: dict[str, Any] = {
            "timestamp": "2026-09-20T15:29:25.947000+00:00",
            "symbol": "BTC/USDC",
            "side": "long",
            "quantity": 0.00522,
            "entry_price": 80457.58,
            "exit_price": 78800.0,
            "exit_reason": "stop_loss_filled",
            "protection_order_id": "2012137",
            "source": "reconcile",
        }
        entry.update(overrides)
        return entry

    def _journal(self, tmp_path: Path, entries: list[dict[str, Any]]) -> Path:
        path = tmp_path / "executor_exits.jsonl"
        path.write_text(
            "".join(f"{json.dumps(entry)}\n" for entry in entries), encoding="utf-8"
        )
        return path

    async def test_books_the_real_fill_price_from_the_executor_journal(self, tmp_path: Path) -> None:

        position = self._position()
        strategy, _, persistence = _strategy(
            position, EXECUTOR_EXIT_PATH=str(self._journal(tmp_path, [self._entry()]))
        )

        await strategy.book_executor_side_exit(
            position, MarketConditions(), "Executor confirmed flat"
        )

        assert strategy.current_position is None
        decision = persistence.async_save_trade_decision.await_args.args[0]
        assert decision.action == "CLOSE_LONG"
        assert decision.price == 78800.0
        assert decision.quantity == pytest.approx(0.00522)
        assert decision.quantity != pytest.approx(position.size)
        assert decision.symbol == "BTC/USDC"
        assert "stop_loss_filled" in decision.reasoning
        assert "2012137" in decision.reasoning
        assert decision.reasoning.lower().count("executor confirmed flat") == 1

    @pytest.mark.parametrize("exit_reason", ["stop_loss_filled", "take_profit_filled"])
    async def test_flags_the_booked_exit_once_for_the_closing_report(self, tmp_path: Path, exit_reason: str) -> None:

        position = self._position()
        strategy, _, _ = _strategy(
            position, EXECUTOR_EXIT_PATH=str(self._journal(tmp_path, [self._entry(exit_reason=exit_reason)]))
        )

        assert strategy.take_executor_side_exit_reason() is None

        await strategy.book_executor_side_exit(
            position, MarketConditions(), "Executor confirmed flat"
        )

        reason = strategy.take_executor_side_exit_reason()
        assert reason is not None
        assert exit_reason in reason
        assert reason.lower().count("executor confirmed flat") == 1
        assert strategy.take_executor_side_exit_reason() is None


    async def test_update_path_books_the_exit_when_executor_reports_flat(self, tmp_path: Path) -> None:

        position = self._position()
        strategy, _, persistence = _strategy(
            position, EXECUTOR_EXIT_PATH=str(self._journal(tmp_path, [self._entry()]))
        )
        strategy._executor_has_position = AsyncMock(return_value=False)

        result = await strategy._handle_existing_position(
            signal="UPDATE",
            confidence="MEDIUM",
            stop_loss=79550.0,
            take_profit=84500.0,
            current_price=81198.56,
            symbol="BTC/USDC",
            reasoning="Hold and manage the open position",
            market_conditions=MarketConditions(),
        )

        assert result is None
        assert strategy.current_position is None
        decision = persistence.async_save_trade_decision.await_args.args[0]
        assert decision.action == "CLOSE_LONG"
        assert decision.price == 78800.0


class TestBlockedTradeStore:
    def test_blocked_trade_round_trip(self, blocked_memory: VectorMemoryService) -> None:

        stored = [
            _store_block(blocked_memory, guard_type=f"guard_{index}", suggested_rr=1.0 + index * 0.1)
            for index in range(3)
        ]
        assert stored == [True, True, True]
        assert blocked_memory.BLOCKED_TRADES_COLLECTION == "system_constraints_rejections"
        assert blocked_memory.get_blocked_trade_count() == 3
        assert blocked_memory._blocked_collection.count() == 3

        results = blocked_memory.get_recent_blocked_trades(n=5)
        assert len(results) == 3
        ids = [result["id"] for result in results]
        assert len(set(ids)) == 3
        assert all(identifier.startswith("blocked_") for identifier in ids)

        result = blocked_memory.get_recent_blocked_trades(n=1)[0]
        assert set(result) >= {
            "id",
            "document",
            "guard_type",
            "direction",
            "confidence",
            "suggested_rr",
            "required_rr",
            "rr_delta",
            "suggested_sl_pct",
            "suggested_tp_pct",
            "suggested_sl",
            "suggested_tp",
            "current_price",
            "volatility_level",
            "reasoning_snippet",
            "timestamp",
            "event_type",
        }
        assert result["guard_type"] == "guard_2"
        assert result["suggested_rr"] == pytest.approx(1.2)
        assert result["required_rr"] == pytest.approx(2.0)
        assert result["rr_delta"] == pytest.approx(1.2 - 2.0)
        assert result["event_type"] == "system_rejection"
        assert result["reasoning_snippet"] == "Test reasoning for LLM feedback"
        assert result["direction"] == "LONG"
        assert result["volatility_level"] == "MEDIUM"


    def test_blocked_trade_feedback_rendering(self, blocked_memory: VectorMemoryService) -> None:

        assert blocked_memory.get_blocked_trade_feedback(n=5) == ""
        assert (
            _store_block(
                blocked_memory,
                suggested_rr=1.2,
                required_rr=2.5,
                reasoning_snippet="Expecting breakout above resistance",
            )
            is True
        )

        feedback = blocked_memory.get_blocked_trade_feedback(n=5)
        assert "CRITICAL FEEDBACK" in feedback
        assert "R/R Minimum Guard" in feedback
        assert "PRE-FLIGHT CHECKLIST" in feedback
        assert "verify the setup against the current Decision Rules" in feedback
        assert "gap:" in feedback
        assert "1.20" in feedback
        assert "2.50" in feedback
        assert "Expecting breakout" in feedback

        assert _store_block(blocked_memory, guard_type="sl_distance_max") is True
        grouped = blocked_memory.get_blocked_trade_feedback(n=10)
        assert "R/R Minimum Guard" in grouped
        assert "SL Too Far (max 10%)" in grouped


class TestExecutorProtectionVersionProbe:
    async def _version(self, body: Any) -> str | None:
        strategy, _, _ = _strategy(
            EXECUTOR_API_ENABLED=True,
            EXECUTOR_API_URL="http://127.0.0.1:9199/decision",
        )
        _probe_stub(strategy, body=body)
        return await strategy.executor_protection_version("BTC/USDT")


class TestBookedFillQuantity:


    def test_paper_close_detail_and_closed_history_keep_low_price_precision(self) -> None:
        strategy, _, _ = _strategy(None)
        strategy.register_position_intent = MagicMock()
        position = make_position(
            symbol="DOGE/USDT", entry_price=0.04825, stop_loss=0.0476, take_profit=0.0512,
        )

        strategy._confirm_paper_close(position, "take_profit", 0.04797)

        detail = strategy.register_position_intent.call_args.kwargs["detail"]
        assert "simulated fill price 0.04797" in detail
        strategy.persistence = SimpleNamespace(
            sqlite_history=SimpleNamespace(query=lambda **_: [{
                "action": "CLOSE_LONG",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "price": 0.04797,
            }])
        )
        history = strategy._get_last_closed_position_info()
        assert history is not None and "at $0.04797" in history
