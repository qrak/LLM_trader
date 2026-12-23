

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


class TestExecutorPayload:
    @pytest.mark.parametrize(
        ("analysis", "decision_overrides", "symbol"),
        [
            pytest.param(None, {}, "BTC/USDC", id="no_analysis"),
            pytest.param({}, {}, "", id="empty_symbol"),
            pytest.param({"signal": "BUY"}, None, "BTC/USDC", id="no_decision"),
            pytest.param({"signal": "HOLD"}, {"action": "HOLD"}, "BTC/USDC", id="hold_signal"),
            pytest.param({"signal": "BUY"}, {"action": "HOLD"}, "BTC/USDC", id="hold_action"),
        ],
    )
    def test_build_suppresses_unusable_inputs(
        self, analysis: dict[str, Any] | None, decision_overrides: dict[str, Any] | None, symbol: str
    ) -> None:
        handler, _ = _handler()
        decision = None if decision_overrides is None else _decision(**decision_overrides)
        assert handler._build(analysis, decision, symbol) is None

    @pytest.mark.parametrize(
        ("config_overrides", "analysis", "decision_overrides", "symbol", "expected", "expected_types"),
        [
            pytest.param(
                {},
                {"signal": "BUY", "reduce_only": False, "leverage": 1},
                {"order_id": "order-20260811160128949603"},
                "BTC/USDC",
                {
                    "symbol": "BTC/USDC",
                    "signal": "BUY",
                    "order_type": "market",
                    "order_id": "order-20260811160128949603",
                    "quantity": 0.15,
                    "entry_price": 70000.0,
                    "stop_loss": 68000.0,
                    "take_profit": 74000.0,
                    "reduce_only": False,
                    "leverage": 1,
                    "confidence": "HIGH",
                    "reasoning": "Breakout confirmation",
                },
                {},
                id="decision_driven",
            ),
            pytest.param(
                {"ENTRY_ORDER_TYPE": "limit"},
                {"signal": "SELL", "reduce_only": "false", "leverage": "3"},
                {
                    "action": "SELL",
                    "quantity": "0.05",
                    "price": "68000.0",
                    "stop_loss": "66000.0",
                    "take_profit": "72000.0",
                    "reasoning": "Strong technical setup",
                },
                "ETH/USDC",
                {
                    "symbol": "ETH/USDC",
                    "signal": "SELL",
                    "order_type": "limit",
                    "order_id": None,
                    "quantity": 0.05,
                    "entry_price": 68000.0,
                    "stop_loss": 66000.0,
                    "take_profit": 72000.0,
                    "reduce_only": False,
                    "leverage": 3,
                    "confidence": "HIGH",
                    "reasoning": "Strong technical setup",
                },
                {
                    "symbol": str,
                    "signal": str,
                    "order_type": str,
                    "quantity": float,
                    "entry_price": float,
                    "stop_loss": float,
                    "take_profit": float,
                    "reduce_only": bool,
                    "leverage": int,
                    "confidence": str,
                    "reasoning": str,
                },
                id="string_payload",
            ),
            pytest.param(
                {},
                {
                    "signal": "BUY",
                    "quantity": 0.5,
                    "entry_price": 50000.0,
                    "stop_loss": 49000.0,
                    "take_profit": 52000.0,
                },
                {
                    "quantity": None,
                    "price": None,
                    "stop_loss": None,
                    "take_profit": None,
                    "reasoning": None,
                    "confidence": None,
                },
                "ETH/USDC",
                {
                    "symbol": "ETH/USDC",
                    "signal": "BUY",
                    "order_type": "market",
                    "order_id": None,
                    "quantity": 0.0,
                    "entry_price": 50000.0,
                    "stop_loss": 49000.0,
                    "take_profit": 52000.0,
                    "reduce_only": False,
                    "leverage": 1,
                    "confidence": "MEDIUM",
                    "reasoning": "",
                },
                {},
                id="analysis_fallback",
            ),
        ],
    )
    def test_build_wire_payload_matrix(
        self,
        config_overrides: dict[str, Any],
        analysis: dict[str, Any],
        decision_overrides: dict[str, Any],
        symbol: str,
        expected: dict[str, Any],
        expected_types: dict[str, type],
    ) -> None:

        handler, _ = _handler(**config_overrides)
        payload = handler._build(analysis, _decision(**decision_overrides), symbol)

        assert _wire(payload) == expected
        for key, expected_type in expected_types.items():
            assert type(payload[key]) is expected_type
        stamp = datetime.fromisoformat(payload["timestamp"])
        assert stamp.tzinfo is not None, "the executor payload must carry an explicit offset"
        elapsed = (datetime.now(timezone.utc) - stamp).total_seconds()
        assert 0 <= elapsed < 60

    @pytest.mark.parametrize(
        ("decision_overrides", "expected"),
        [
            pytest.param(
                {"price": float("inf"), "stop_loss": float("-inf"), "take_profit": None, "quantity": float("nan")},
                {"quantity": 0.0, "entry_price": None, "stop_loss": None, "take_profit": None},
                id="non_finite",
            ),
            pytest.param(
                {"quantity": "abc", "price": "abc", "stop_loss": "abc", "take_profit": "abc"},
                {"quantity": 0.0, "entry_price": None, "stop_loss": None, "take_profit": None},
                id="unparseable",
            ),
            pytest.param(
                {"quantity": -0.5},
                {"quantity": -0.5, "entry_price": 70000.0, "stop_loss": 68000.0, "take_profit": 74000.0},
                id="negative_quantity_unclamped",
            ),
        ],
    )
    def test_build_numeric_guards(
        self, decision_overrides: dict[str, Any], expected: dict[str, Any]
    ) -> None:

        handler, _ = _handler()
        payload = handler._build({"signal": "BUY"}, _decision(**decision_overrides), "BTC/USDC")
        assert {key: payload[key] for key in expected} == expected

    def test_build_order_id_is_stringified_or_none(self) -> None:

        handler, _ = _handler()
        carried = handler._build({"signal": "SELL"}, _decision(order_id="order-20260811160128949603"), "BTC/USDC")
        assert carried["order_id"] == "order-20260811160128949603"
        assert handler._build({"signal": "BUY"}, _decision(order_id=None), "BTC/USDC")["order_id"] is None
        assert handler._build({"signal": "BUY"}, _decision(order_id=""), "BTC/USDC")["order_id"] is None

    @pytest.mark.parametrize(
        ("reduce_only", "leverage", "expected_reduce_only", "expected_leverage"),
        [
            pytest.param("false", "5x", False, 1, id="string_false_and_unparseable_leverage"),
            pytest.param("true", "0", True, 1, id="string_true_and_below_floor_leverage"),
            pytest.param("on", "3.7", True, 3, id="token_true_and_fractional_leverage"),
            pytest.param("0", float("nan"), False, 1, id="token_false_and_non_finite_leverage"),
            pytest.param(2, 100, True, 100, id="numeric_truthy_and_large_leverage"),
        ],
    )
    def test_build_parses_llm_boolean_and_leverage_tokens(
        self, reduce_only: Any, leverage: Any, expected_reduce_only: bool, expected_leverage: int
    ) -> None:

        handler, _ = _handler()
        analysis = {"signal": "BUY", "reduce_only": reduce_only, "leverage": leverage}
        payload = handler._build(analysis, _decision(), "BTC/USDC")

        assert payload["reduce_only"] is expected_reduce_only
        assert type(payload["reduce_only"]) is bool
        assert payload["leverage"] == expected_leverage
        assert type(payload["leverage"]) is int

    def test_actionable_signals_contract(self) -> None:

        assert type(ACTIONABLE_SIGNALS) is frozenset
        assert ACTIONABLE_SIGNALS == frozenset({"BUY", "SELL", "CLOSE", "UPDATE", "LONG", "SHORT"})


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

    async def test_take_profit_below_the_live_price_never_reaches_the_executor(self) -> None:

        strategy, logger = self._open_position_strategy()
        analysis = {
            "signal": "HOLD",
            "confidence": 80,
            "stop_loss": 95.0,
            "take_profit": 102.0,
            "reasoning": "move the target below market",
        }

        decision = await strategy.process_analysis(
            {"current_price": 105.0, "analysis": analysis}, "BTC/USDC", market_price=105.0
        )

        current = strategy.current_position
        assert decision is None
        assert current is not None and current.take_profit == 110.0
        assert any("live price" in str(call) for call in logger.warning.call_args_list)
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

    async def test_hold_past_the_threshold_moves_the_stop_to_entry(self) -> None:

        strategy, _ = self._ratchet_strategy(
            entry_price=100.0, stop_loss=95.0, take_profit=110.0
        )

        decision = await strategy.process_analysis(
            self._hold(), "BTC/USDC", market_price=105.0
        )

        current = strategy.current_position
        assert decision is not None and decision.action == "UPDATE"
        assert current is not None and current.stop_loss == 100.0
        assert (decision.stop_loss, decision.take_profit) == (100.0, 110.0)

    async def test_hold_past_the_threshold_applies_fee_and_slippage_to_breakeven(self) -> None:
        policy = StopLossTighteningPolicy.from_config(make_config(SL_PROFIT_LOCK_ENABLED=False))
        position = make_position(
            entry_price=100.0, stop_loss=95.0, take_profit=110.0, size=1.0, entry_fee=0.075
        )
        strategy, _, _ = _strategy(position=position, tightening_policy=policy)
        strategy.extractor = PositionExtractor()

        decision = await strategy.process_analysis(
            self._hold(), "BTC/USDC", market_price=105.0
        )

        current = strategy.current_position
        expected = (100.0 + 0.075) / ((1 - 0.00075) * (1 - 0.0005))
        assert decision is not None and decision.action == "UPDATE"
        assert current is not None and current.stop_loss == pytest.approx(expected)
        assert current.stop_loss > position.entry_price

    async def test_hold_below_the_threshold_leaves_the_stop_alone(self) -> None:

        strategy, _ = self._ratchet_strategy(
            entry_price=100.0, stop_loss=95.0, take_profit=120.0
        )

        decision = await strategy.process_analysis(
            {"current_price": 109.0, "analysis": self._hold()["analysis"]},
            "BTC/USDC",
            market_price=109.0,
        )

        current = strategy.current_position
        assert decision is None
        assert current is not None and current.stop_loss == 95.0

    async def test_a_worse_proposal_is_clamped_to_the_entry(self) -> None:

        strategy, _ = self._ratchet_strategy(
            entry_price=100.0, stop_loss=95.0, take_profit=110.0
        )

        decision = await strategy.process_analysis(
            self._hold(stop_loss=97.0, take_profit=110.0), "BTC/USDC", market_price=105.0
        )

        current = strategy.current_position
        assert decision is not None and decision.action == "UPDATE"
        assert current is not None and current.stop_loss == 100.0

    async def test_a_tighter_proposal_is_kept(self) -> None:

        strategy, _ = self._ratchet_strategy(
            entry_price=100.0, stop_loss=95.0, take_profit=110.0
        )

        decision = await strategy.process_analysis(
            self._hold(stop_loss=102.0, take_profit=110.0), "BTC/USDC", market_price=105.0
        )

        current = strategy.current_position
        assert decision is not None and decision.action == "UPDATE"
        assert current is not None and current.stop_loss == 102.0

    async def test_a_protected_stop_is_never_widened_back(self) -> None:

        strategy, logger = self._ratchet_strategy(
            entry_price=100.0, stop_loss=100.0, take_profit=110.0
        )

        decision = await strategy.process_analysis(
            self._hold(stop_loss=97.0, take_profit=110.0), "BTC/USDC", market_price=105.0
        )

        current = strategy.current_position
        assert decision is None
        assert current is not None and current.stop_loss == 100.0
        assert any("REJECTED SL widening" in str(call) for call in logger.warning.call_args_list)
        assert strategy.position_intents().recent(1)[0].state == "refused"

    async def test_the_short_side_uses_the_same_floor(self) -> None:

        strategy, _ = self._ratchet_strategy(
            direction="SHORT", entry_price=100.0, stop_loss=105.0, take_profit=90.0
        )

        decision = await strategy.process_analysis(
            {"current_price": 95.0, "analysis": self._hold()["analysis"]},
            "BTC/USDC",
            market_price=95.0,
        )

        current = strategy.current_position
        assert decision is not None and decision.action == "UPDATE"
        assert current is not None and current.stop_loss == 100.0
        assert (decision.stop_loss, decision.take_profit) == (100.0, 90.0)

    async def test_the_floor_is_not_gated_by_a_learned_tightening_threshold(self) -> None:

        strategy, _, _ = _strategy(
            position=make_position(entry_price=100.0, stop_loss=95.0, take_profit=120.0),
            tightening_policy=StopLossTighteningPolicy(
                breakeven_progress=0.3, profit_lock_enabled=False
            ),
        )
        strategy.extractor = PositionExtractor()
        strategy.brain_service.get_dynamic_thresholds.return_value = {
            "sl_tightening": {
                "learned_threshold": 0.40,
                "sample_count": 20,
                "effective_sample_count": 15.0,
            },
        }

        decision = await strategy.process_analysis(
            {"current_price": 107.0, "analysis": self._hold()["analysis"]},
            "BTC/USDC",
            market_price=107.0,
        )

        current = strategy.current_position
        assert decision is not None and decision.action == "UPDATE"
        assert current is not None and current.stop_loss == 100.0

    async def test_the_floor_survives_an_equal_proposal(self) -> None:

        strategy, _, _ = _strategy(
            position=make_position(entry_price=100.0, stop_loss=95.0, take_profit=120.0),
            tightening_policy=StopLossTighteningPolicy(
                breakeven_progress=0.3, profit_lock_enabled=False
            ),
        )
        strategy.extractor = PositionExtractor()
        strategy.brain_service.get_dynamic_thresholds.return_value = {
            "sl_tightening": {
                "learned_threshold": 0.40,
                "sample_count": 20,
                "effective_sample_count": 15.0,
            },
        }

        decision = await strategy.process_analysis(
            self._hold(stop_loss=100.0, take_profit=120.0), "BTC/USDC", market_price=107.0
        )

        current = strategy.current_position
        assert decision is not None and decision.action == "UPDATE"
        assert current is not None and current.stop_loss == 100.0

    async def test_the_floor_survives_a_rejected_tighter_proposal(self) -> None:

        strategy, _, _ = _strategy(
            position=make_position(entry_price=100.0, stop_loss=95.0, take_profit=110.0),
            tightening_policy=StopLossTighteningPolicy(breakeven_progress=0.2),
        )
        strategy.extractor = PositionExtractor()
        strategy.brain_service.get_dynamic_thresholds.return_value = {
            "sl_tightening": {
                "learned_threshold": 0.60,
                "sample_count": 20,
                "effective_sample_count": 15.0,
            },
        }

        decision = await strategy.process_analysis(
            {"current_price": 103.0, "analysis": self._hold(stop_loss=102.0, take_profit=110.0)["analysis"]},
            "BTC/USDC",
            market_price=103.0,
        )

        current = strategy.current_position
        assert decision is not None and decision.action == "UPDATE"
        assert current is not None and current.stop_loss == 100.0

    async def test_no_floor_without_a_fresh_market_price(self) -> None:

        strategy, _ = self._ratchet_strategy(
            entry_price=100.0, stop_loss=95.0, take_profit=110.0
        )

        decision = await strategy.process_analysis(
            self._hold(), "BTC/USDC", market_price=None
        )

        current = strategy.current_position
        assert decision is None
        assert current is not None and current.stop_loss == 95.0

    async def test_a_snapshot_eligible_floor_still_needs_the_fresh_price(self) -> None:

        strategy, _, _ = _strategy(
            position=make_position(
                direction="SHORT",
                entry_price=60210.14,
                stop_loss=61400.0,
                take_profit=57415.0,
                atr_at_entry=1458.03,
            ),
            tightening_policy=StopLossTighteningPolicy(breakeven_progress=0.30),
        )
        strategy.extractor = PositionExtractor()
        payload = self._hold(stop_loss=60210.14, take_profit=57415.0)
        payload["current_price"] = 59242.49

        decision = await strategy.process_analysis(
            payload, "BTC/USDC", market_price=59517.14
        )

        current = strategy.current_position
        assert decision is None
        assert current is not None and current.stop_loss == 61400.0
        intent = strategy.position_intents().recent(1)[0]
        assert intent.state == "refused"
        assert "noise buffer" in (intent.detail or "")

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

    async def test_a_discarded_update_does_not_clobber_newer_levels(self) -> None:

        strategy, _ = self._ratchet_strategy(
            entry_price=100.0, stop_loss=95.0, take_profit=110.0
        )
        strategy.config.EXECUTOR_API_ENABLED = True
        strategy.config.EXECUTOR_API_URL = "http://127.0.0.1:1"
        strategy._executor_has_position = AsyncMock(return_value=True)
        decision = await strategy.process_analysis(self._hold(), "BTC/USDC", market_price=105.0)
        assert decision is not None
        strategy.current_position = dataclasses.replace(
            strategy.current_position, stop_loss=101.0
        )

        await strategy.revert_unforwarded_update(
            order_id=decision.order_id,
            reason="the protection version changed during the analysis",
        )

        current = strategy.current_position
        assert current is not None and current.stop_loss == 101.0
        refused = strategy.position_intents().get_by_order(decision.order_id)
        assert refused is not None and refused.state == "refused"

    async def test_a_discarded_update_refuses_only_its_own_intent(self) -> None:

        strategy, _ = self._ratchet_strategy(
            entry_price=100.0, stop_loss=95.0, take_profit=110.0
        )
        position_id = position_identity(strategy.current_position)
        first = strategy.register_position_intent(
            INTENT_ACTION_UPDATE,
            "BTC/USDC",
            order_id="update-a",
            position_id=position_id,
            payload={
                "old_stop_loss": 95.0,
                "old_take_profit": 110.0,
                "new_stop_loss": 100.0,
                "new_take_profit": 110.0,
            },
        )
        second = strategy.register_position_intent(
            INTENT_ACTION_UPDATE,
            "BTC/USDC",
            order_id="update-b",
            position_id=position_id,
            payload={
                "old_stop_loss": 100.0,
                "old_take_profit": 110.0,
                "new_stop_loss": 101.0,
                "new_take_profit": 110.0,
            },
        )
        strategy.current_position = dataclasses.replace(
            strategy.current_position, stop_loss=101.0
        )

        await strategy.revert_unforwarded_update(order_id="update-a", reason="stale")

        assert strategy.position_intents().get(first.key).state == "refused"
        assert strategy.position_intents().get(second.key).state == "pending"
        assert strategy.current_position.stop_loss == 101.0

    async def test_a_discarded_update_never_restores_levels_onto_a_new_position(self) -> None:

        strategy, _ = self._ratchet_strategy(
            entry_price=100.0, stop_loss=95.0, take_profit=110.0
        )
        intent = strategy.register_position_intent(
            INTENT_ACTION_UPDATE,
            "BTC/USDC",
            order_id="update-a",
            position_id=position_identity(strategy.current_position),
            payload={
                "old_stop_loss": 95.0,
                "old_take_profit": 110.0,
                "new_stop_loss": 100.0,
                "new_take_profit": 110.0,
            },
        )
        strategy.current_position = make_position(
            entry_price=100.0,
            stop_loss=100.0,
            take_profit=110.0,
            entry_time=datetime(2026, 9, 22, tzinfo=timezone.utc),
        )

        await strategy.revert_unforwarded_update(order_id="update-a", reason="stale")

        assert strategy.position_intents().get(intent.key).state == "refused"
        assert strategy.current_position.stop_loss == 100.0

    async def test_the_update_payload_carries_both_legs_when_the_model_sends_none(self) -> None:

        strategy, _ = self._ratchet_strategy(
            entry_price=100.0, stop_loss=95.0, take_profit=110.0
        )
        analysis = self._hold()["analysis"]

        decision = await strategy.process_analysis(
            self._hold(), "BTC/USDC", market_price=105.0
        )

        handler, _ = _handler()
        payload = handler._build(analysis, decision, "BTC/USDC")
        assert payload is not None
        assert (payload["signal"], payload["stop_loss"], payload["take_profit"]) == (
            "UPDATE",
            100.0,
            110.0,
        )

    async def test_the_forced_update_states_the_bot_overrode_the_analysis(self) -> None:

        strategy, _ = self._ratchet_strategy(
            entry_price=100.0, stop_loss=95.0, take_profit=110.0
        )

        decision = await strategy.process_analysis(
            self._hold(reasoning="no update is valid"), "BTC/USDC", market_price=105.0
        )

        assert decision is not None and decision.action == "UPDATE"
        assert decision.reasoning.startswith("Bot policy override — ")
        assert "breakeven floor" in decision.reasoning
        assert "$100.00" in decision.reasoning
        assert "Updated position parameters" not in decision.reasoning
        intent = strategy.position_intents().recent(1)[0]
        assert intent.payload["bot_override"] in decision.reasoning

    async def test_the_override_survives_executor_confirmation_in_the_next_prompt(self) -> None:

        strategy, _ = self._ratchet_strategy(
            entry_price=100.0, stop_loss=95.0, take_profit=110.0
        )
        strategy.config.EXECUTOR_API_ENABLED = True
        strategy.config.EXECUTOR_API_URL = "http://127.0.0.1:1"
        strategy._executor_has_position = AsyncMock(return_value=True)

        await strategy.process_analysis(self._hold(), "BTC/USDC", market_price=105.0)
        intent = strategy.position_intents().recent(1)[0]
        strategy.confirm_position_intent(
            intent.key,
            source="executor_verdict_journal",
            detail="executor receipt: executed (UPDATE applied on the exchange)",
        )
        confirmed = strategy.position_intents().get(intent.key)
        context = strategy.get_position_context(current_price=105.0)

        assert confirmed is not None and confirmed.state == "confirmed"
        assert confirmed.detail == "executor receipt: executed (UPDATE applied on the exchange)"
        assert str(confirmed.payload["bot_override"]) in context
        assert "### Last Action Outcome" in context
        assert "- Bot override — " in context
        assert "breakeven floor" in context
        assert "$100.00" in context

    async def test_a_clamped_proposal_names_the_requested_level(self) -> None:

        strategy, _ = self._ratchet_strategy(
            entry_price=100.0, stop_loss=95.0, take_profit=110.0
        )

        decision = await strategy.process_analysis(
            self._hold(stop_loss=97.0, take_profit=110.0), "BTC/USDC", market_price=105.0
        )

        assert decision is not None and decision.action == "UPDATE"
        assert "proposed $97.00" in decision.reasoning
        assert "clamped it to $100.00" in decision.reasoning

    async def test_a_model_tightening_keeps_the_normal_reasoning(self) -> None:

        strategy, _ = self._ratchet_strategy(
            entry_price=100.0, stop_loss=95.0, take_profit=110.0
        )

        decision = await strategy.process_analysis(
            self._hold(stop_loss=102.0, take_profit=110.0), "BTC/USDC", market_price=105.0
        )

        assert decision is not None
        assert decision.reasoning == "Updated position parameters. wait"
        intent = strategy.position_intents().recent(1)[0]
        assert "bot_override" not in intent.payload
        assert "- Bot override" not in strategy.get_position_context(current_price=105.0)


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

    @pytest.mark.parametrize(
        ("analysis", "decision_overrides", "symbol", "executor_enabled"),
        [
            pytest.param(None, {}, "BTC/USDC", True, id="no_analysis"),
            pytest.param({"signal": "BUY"}, {}, "", True, id="empty_symbol"),
            pytest.param({"signal": "BUY"}, {"action": "HOLD"}, "BTC/USDC", True, id="hold_decision"),
            pytest.param({"signal": "BUY"}, {}, "BTC/USDC", False, id="executor_disabled"),
        ],
    )
    async def test_handle_produces_nothing_for_unbuildable_or_disabled_input(
        self, analysis: dict[str, Any] | None, decision_overrides: dict[str, Any], symbol: str, executor_enabled: bool
    ) -> None:

        handler, persistence = _handler(EXECUTOR_API_ENABLED=executor_enabled)
        handler._forward = AsyncMock()

        result = await handler.handle(analysis, _decision(**decision_overrides), symbol)

        assert result is False
        assert handler._forward.await_count == 0
        assert persistence.save_latest_decision.call_count == 0
        assert persistence.clear_latest_decision.call_count == 0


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

    async def test_a_transport_failure_is_retried_before_the_dead_letter(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:

        monkeypatch.setattr("src.utils.decorators.asyncio.sleep", AsyncMock())
        handler, _ = _handler(dead_letter_path=tmp_path / "failed_forwards.jsonl")
        client = MagicMock()
        client.post = AsyncMock(side_effect=httpx.ConnectError("executor down"))

        with patch("src.trading.executor_handler.httpx.AsyncClient", return_value=client):
            with pytest.raises(httpx.ConnectError):
                await handler._forward(dict(FORWARD_PAYLOAD))

        assert client.post.await_count == 4, "three retries after the first attempt"
    async def test_forward_reuses_one_client_until_close(self, tmp_path: Path) -> None:

        handler, _ = _handler(dead_letter_path=tmp_path / "failed_forwards.jsonl")
        client = _http_client(200)

        with patch("src.trading.executor_handler.httpx.AsyncClient", return_value=client) as client_class:
            assert await handler._forward(dict(FORWARD_PAYLOAD)) is True
            assert await handler._forward(dict(FORWARD_PAYLOAD)) is True
            assert client_class.call_count == 1
            assert client.post.await_count == 2
            assert handler._http_client is client
            await handler.close()

        assert client.aclose.await_count == 1
        assert handler._http_client is None

    async def test_dead_letter_appends_and_logs_write_failure(self, tmp_path: Path) -> None:

        journal = tmp_path / "failed_forwards.jsonl"
        handler, _ = _handler(dead_letter_path=journal)
        first = {"timestamp": "2026-07-23T12:00:00.000000", "symbol": "BTC/USDC", "signal": "BUY"}
        second = {"timestamp": "2026-07-23T12:05:00.000000", "symbol": "ETH/USDC", "signal": "SELL"}

        await handler._write_dead_letter(first)
        await handler._write_dead_letter(second)
        assert [json.loads(line) for line in journal.read_text(encoding="utf-8").splitlines()] == [first, second]

        blocker = tmp_path / "blocker"
        blocker.write_text("not a directory", encoding="utf-8")
        handler._dead_letter_path = blocker / "sub" / "failed_forwards.jsonl"
        await handler._write_dead_letter(first)

        handler.logger.error.assert_called_once_with("Failed to write dead-letter entry", exc_info=True)
        assert not (blocker / "sub").exists()

    def test_the_dead_letter_queue_follows_the_configured_data_dir(self) -> None:

        handler, _ = _handler(DATA_DIR="mydata")

        assert handler._dead_letter_path == Path("mydata") / "trading" / "failed_forwards.jsonl"

    async def test_dead_letter_replay_keeps_unacknowledged_entries(self, tmp_path: Path) -> None:

        journal = tmp_path / "failed_forwards.jsonl"
        first = {"timestamp": _fresh_stamp(), "symbol": "BTC/USDC", "signal": "BUY"}
        second = {"timestamp": _fresh_stamp(), "symbol": "ETH/USDC", "signal": "SELL"}
        journal.write_text("".join(f"{json.dumps(entry)}\n" for entry in (first, second)), encoding="utf-8")
        handler, _ = _handler(dead_letter_path=journal)
        client = _http_client(200)
        client.post = AsyncMock(side_effect=[_response(200), _response(500), _response(200)])
        with patch("src.trading.executor_handler.httpx.AsyncClient", return_value=client):
            assert await handler._forward(dict(FORWARD_PAYLOAD)) is True
        assert [json.loads(line) for line in journal.read_text(encoding="utf-8").splitlines()] == [first]

        handler, _ = _handler(dead_letter_path=journal)
        client = _http_client(200)
        with patch("src.trading.executor_handler.httpx.AsyncClient", return_value=client):
            assert await handler._forward(dict(FORWARD_PAYLOAD)) is True
        assert journal.exists() is False
        assert client.post.await_count == 2

        journal.write_text("not json\n", encoding="utf-8")
        handler, _ = _handler(dead_letter_path=journal)
        client = _http_client(200)
        with patch("src.trading.executor_handler.httpx.AsyncClient", return_value=client):
            assert await handler._forward(dict(FORWARD_PAYLOAD)) is True
        assert journal.exists() is True
        handler.logger.error.assert_called_once_with("Dead-letter replay failed", exc_info=True)

    async def test_dead_letter_replay_drops_entries_past_the_phantom_grace_window(
        self, tmp_path: Path
    ) -> None:

        journal = tmp_path / "failed_forwards.jsonl"
        stale = {"timestamp": _fresh_stamp(20 * 60), "symbol": "BTC/USDC", "signal": "BUY"}
        fresh = {"timestamp": _fresh_stamp(60), "symbol": "ETH/USDC", "signal": "SELL"}
        journal.write_text(
            "".join(f"{json.dumps(entry)}\n" for entry in (stale, fresh)), encoding="utf-8"
        )
        handler, _ = _handler(dead_letter_path=journal)
        client = _http_client(200)

        with patch("src.trading.executor_handler.httpx.AsyncClient", return_value=client):
            assert await handler._forward(dict(FORWARD_PAYLOAD)) is True

        assert [call.kwargs["json"] for call in client.post.await_args_list] == [FORWARD_PAYLOAD, fresh]
        assert journal.exists() is False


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
            social_sentiment="BEARISH",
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
        assert loaded.conditions_at_entry.social_sentiment == "BEARISH"
        assert loaded.conditions_at_entry.portfolio_pnl_pct == -1.3
        assert manager.validate_loaded_position() == []

    def test_position_file_without_conditions_snapshot_is_refused(self, tmp_path: Path) -> None:

        manager = PersistenceManager(null_logger(), data_dir=str(tmp_path))
        manager.positions_file.write_text(
            json.dumps(
                {
                    "entry_price": 100.0,
                    "stop_loss": 95.0,
                    "take_profit": 110.0,
                    "size": 1.0,
                    "entry_time": "2026-04-30T00:00:00+00:00",
                    "confidence": "HIGH",
                    "direction": "LONG",
                    "symbol": "BTC/USDC",
                }
            ),
            encoding="utf-8",
        )
        assert manager.load_position() is None

    def test_position_file_without_exit_snapshot_defaults_to_unknown(self, tmp_path: Path) -> None:

        manager = PersistenceManager(null_logger(), data_dir=str(tmp_path))
        manager.positions_file.write_text(
            json.dumps(
                {
                    "entry_price": 100.0,
                    "stop_loss": 95.0,
                    "take_profit": 110.0,
                    "size": 1.0,
                    "entry_time": "2026-04-30T00:00:00+00:00",
                    "confidence": "HIGH",
                    "direction": "LONG",
                    "symbol": "BTC/USDC",
                    "conditions_at_entry": make_market_conditions().to_dict(),
                }
            ),
            encoding="utf-8",
        )
        loaded = manager.load_position()

        assert loaded.stop_loss_type_at_entry == "unknown"
        assert loaded.stop_loss_check_interval_at_entry == "unknown"
        assert loaded.take_profit_type_at_entry == "unknown"
        assert loaded.take_profit_check_interval_at_entry == "unknown"
        assert loaded.order_book_bias_at_entry == "BALANCED"
        assert loaded.conditions_at_entry.trend_direction == "NEUTRAL"

    def test_position_file_corrupt_json_loads_as_none(self, tmp_path: Path) -> None:

        manager = PersistenceManager(null_logger(), data_dir=str(tmp_path))
        manager.positions_file.write_text('{"entry_price": 100.0, "stop_loss":', encoding="utf-8")
        assert manager.load_position() is None
        manager.logger.error.assert_called_once()
        warnings = manager.validate_loaded_position()
        assert warnings and "could not be parsed" in warnings[0]

    def test_failed_position_write_keeps_the_cache_invalid_then_recovers(self, tmp_path: Path) -> None:

        manager = PersistenceManager(null_logger(), data_dir=str(tmp_path))
        position = make_position()

        with patch("src.managers.persistence_manager.os.replace", side_effect=OSError("disk full")):
            manager.save_position(position, strict=False)
        assert manager._position_cache_valid is False
        assert manager.positions_file.exists() is False
        assert manager.load_position() is None

        manager.save_position(position)
        assert manager._position_cache_valid is True
        assert manager.load_position() is position
        reloaded = PersistenceManager(null_logger(), data_dir=str(tmp_path)).load_position()
        assert reloaded.entry_price == 50000.0
        assert reloaded.stop_loss == 49000.0

        manager.save_position(None)
        assert manager._position_cache_valid is True
        assert manager.positions_file.exists() is False
        assert manager.load_position() is None

    def test_failed_position_write_fails_loudly_by_default(self, tmp_path: Path) -> None:
        manager = PersistenceManager(null_logger(), data_dir=str(tmp_path))

        with patch("src.managers.persistence_manager.os.replace", side_effect=OSError("disk full")):
            with pytest.raises(OSError, match="disk full"):
                manager.save_position(make_position())

        assert manager._position_cache_valid is False

    def test_a_locked_position_file_cannot_resurrect_a_closed_position(self, tmp_path: Path) -> None:

        manager = PersistenceManager(null_logger(), data_dir=str(tmp_path))
        manager.save_position(make_position())

        with patch.object(Path, "unlink", side_effect=PermissionError(13, "locked")):
            manager.save_position(None)

        assert manager.load_position() is None
        assert PersistenceManager(null_logger(), data_dir=str(tmp_path)).load_position() is None

    def test_save_trade_decision_returns_monotonic_row_ids(self, tmp_path: Path) -> None:

        manager = PersistenceManager(null_logger(), data_dir=str(tmp_path))
        closed = _decision(
            action="CLOSE_SHORT",
            price=63671.19,
            stop_loss=None,
            take_profit=None,
            quantity=0.0,
            fee=0.3702,
            reasoning="Position closed: stop_loss",
        )
        row_id = manager.save_trade_decision(closed)
        second_id = manager.save_trade_decision(_decision(action="BUY", price=63826.23, quantity=0.0))

        assert type(row_id) is int
        assert row_id > 0
        assert second_id > row_id
        rows = {row["id"]: row for row in manager.sqlite_history.query()}
        assert rows[row_id]["action"] == "CLOSE_SHORT"
        assert rows[row_id]["fee"] == 0.3702
        assert rows[second_id]["action"] == "BUY"

    @pytest.mark.parametrize(
        ("rows", "expected_reasoning"),
        [
            pytest.param(
                [
                    {"timestamp": "2026-04-30T12:00:00.010000+00:00", "symbol": "ETH/USDC", "action": "BUY", "confidence": "HIGH", "price": 2000.0, "reasoning": "Wrong symbol"},
                    {"timestamp": "2026-04-30T12:00:00.020000+00:00", "symbol": "BTC/USDC", "action": "BUY", "confidence": "MEDIUM", "price": 100.0, "reasoning": "Expected entry"},
                    {"timestamp": "2026-04-30T12:00:00.400000+00:00", "symbol": "BTC/USDC", "action": "BUY", "confidence": "LOW", "price": 101.0, "reasoning": "Later entry"},
                ],
                "Expected entry",
                id="nearest_symbol_match",
            ),
            pytest.param(
                [{"timestamp": "2026-04-30T12:00:00.600000+00:00", "symbol": "BTC/USDC", "action": "BUY", "confidence": "HIGH", "price": 100.0, "reasoning": "Too late"}],
                None,
                id="outside_match_tolerance",
            ),
            pytest.param(
                [{"timestamp": "2026-04-30T12:00:00.000000+00:00", "symbol": "BTC/USDC", "action": "CLOSE", "confidence": "HIGH", "price": 100.0, "reasoning": "Exit row"}],
                None,
                id="non_entry_action_ignored",
            ),
        ],
    )
    def test_entry_decision_lookup_matrix(
        self, tmp_path: Path, rows: list[dict[str, Any]], expected_reasoning: str | None
    ) -> None:

        manager = PersistenceManager(null_logger(), data_dir=str(tmp_path))
        for record in rows:
            manager.sqlite_history.insert(record)

        decision = manager.get_entry_decision_for_position(
            datetime(2026, 4, 30, 12, 0, 0, tzinfo=timezone.utc), symbol="BTC/USDC"
        )

        if expected_reasoning is None:
            assert decision is None
        else:
            assert decision.reasoning == expected_reasoning
            assert decision.symbol == "BTC/USDC"
            assert decision.price == 100.0

    def test_latest_decision_fallback_file_lifecycle(self, tmp_path: Path) -> None:

        manager = PersistenceManager(null_logger(), data_dir=str(tmp_path))
        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "symbol": "BTC/USDC",
            "signal": "BUY",
            "order_type": "limit",
            "quantity": 0.01,
            "entry_price": 10.0,
            "stop_loss": 9.0,
            "take_profit": 12.0,
            "reduce_only": False,
            "leverage": 1,
            "confidence": "HIGH",
            "reasoning": "unit",
        }
        manager.save_latest_decision(payload)
        path = tmp_path / "latest_decision.json"

        assert json.loads(path.read_text(encoding="utf-8")) == payload
        assert list(tmp_path.glob("*.json")) == [path]

        manager.clear_latest_decision()
        assert path.exists() is False
        manager.clear_latest_decision()
        assert path.exists() is False


class TestExecutorHandshake:
    @pytest.mark.parametrize(
        "failure",
        [
            httpx.ConnectError("All connection attempts failed"),
            httpx.ConnectTimeout("Connection timed out"),
            httpx.ReadTimeout("Read timed out"),
            httpx.ReadError("Connection reset"),
            httpx.RemoteProtocolError("Server disconnected"),
        ],
        ids=["offline", "connect_timeout", "read_timeout", "connection_reset", "disconnect"],
    )
    async def test_transport_failure_warns_and_recovers(self, failure: httpx.TransportError) -> None:

        position = make_position()
        strategy, logger, persistence = _strategy(
            position, EXECUTOR_API_ENABLED=True, EXECUTOR_API_URL=EXECUTOR_URL,
        )
        strategy._last_executor_position_payload = {"open": True}
        client = _probe_stub(strategy, exc=failure)

        assert await strategy._executor_has_position(position.symbol) is None
        assert strategy._last_executor_position_payload is None
        assert strategy.current_position is position
        persistence.async_save_position.assert_not_awaited()
        persistence.async_save_trade_decision.assert_not_awaited()
        logger.error.assert_not_called()
        logger.warning.assert_called_once_with(
            "Executor unavailable for %s (%s) — position state remains unverified; "
            "local position unchanged.",
            position.symbol, type(failure).__name__,
        )

        response = httpx.Response(200, json={"open": True, "symbol": position.symbol})
        client.get.side_effect = None
        client.get.return_value = response
        assert await strategy._executor_has_position(position.symbol) is True
        assert strategy._last_executor_position_payload == response.json()
        logger.error.assert_not_called()
        assert logger.warning.call_count == 1

    async def test_real_refused_connection_retains_unverified_position(self) -> None:

        position = make_position()
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as endpoint:
            endpoint.bind(("127.0.0.1", 0))
            port = endpoint.getsockname()[1]
            strategy, logger, persistence = _strategy(
                position, EXECUTOR_API_ENABLED=True,
                EXECUTOR_API_URL=f"http://127.0.0.1:{port}/decision",
            )
            async with httpx.AsyncClient(timeout=1.0, trust_env=False) as client:
                strategy._http_client = client
                outcome = await strategy.reconcile_local_position(source="startup")

        assert outcome.state == "unverified"
        assert outcome.exit_booked is False
        assert strategy.current_position is position
        assert strategy._last_executor_position_payload is None
        persistence.async_save_position.assert_not_awaited()
        persistence.async_save_trade_decision.assert_not_awaited()
        logger.error.assert_not_called()
        logger.warning.assert_called_once()
        assert logger.warning.call_args.args[2] in {"ConnectError", "ConnectTimeout"}
        assert not logger.warning.call_args.kwargs.get("exc_info", False)

    async def test_unexpected_probe_failure_keeps_error_traceback(self) -> None:

        strategy, logger, _ = _strategy(
            make_position(), EXECUTOR_API_ENABLED=True, EXECUTOR_API_URL=EXECUTOR_URL,
        )
        _probe_stub(strategy, exc=RuntimeError("unexpected failure"))

        assert await strategy._executor_has_position("BTC/USDC") is None
        logger.error.assert_called_once()
        assert logger.error.call_args.kwargs["exc_info"] is True
        logger.warning.assert_not_called()

    @pytest.mark.parametrize(
        ("config_overrides", "status_code", "body", "probe_exc", "expected", "expected_query_url"),
        [
            pytest.param({"EXECUTOR_API_ENABLED": False}, None, None, None, True, None, id="disabled_assumes_open"),
            pytest.param({"EXECUTOR_API_URL": ""}, None, None, None, True, None, id="unconfigured_url_assumes_open"),
            pytest.param({}, 200, {"open": False}, None, False, POSITION_URL, id="decision_suffix_stripped"),
            pytest.param({"EXECUTOR_API_URL": "http://127.0.0.1:9199/decision/"}, 200, {"open": False}, None, False, POSITION_URL, id="trailing_slash_stripped"),
            pytest.param({"EXECUTOR_API_URL": "http://executor:8000"}, 200, {"open": True}, None, True, "http://executor:8000/position", id="base_url_without_suffix"),
            pytest.param({}, 200, {}, None, False, POSITION_URL, id="unknown_body_reads_closed"),
            pytest.param({}, 200, {"open": "false"}, None, True, POSITION_URL, id="stringified_false_is_truthy"),
            pytest.param({}, 404, None, None, None, POSITION_URL, id="http_error_unverifiable"),
            pytest.param({}, None, None, RuntimeError("connection refused"), None, POSITION_URL, id="network_error_unverifiable"),
        ],
    )
    async def test_position_probe_matrix(
        self,
        config_overrides: dict[str, Any],
        status_code: int | None,
        body: Any,
        probe_exc: Exception | None,
        expected: bool | None,
        expected_query_url: str | None,
    ) -> None:

        config = {"EXECUTOR_API_ENABLED": True, "EXECUTOR_API_URL": EXECUTOR_URL, **config_overrides}
        strategy, _, _ = _strategy(make_position(), **config)
        client = _probe_stub(strategy, status_code if status_code is not None else 200, body, probe_exc)

        assert await strategy._executor_has_position("BTC/USDC") is expected
        if expected_query_url is None:
            assert client.get.await_count == 0
        else:
            assert client.get.await_args.args == (expected_query_url,)
            assert client.get.await_args.kwargs == {"params": {"symbol": "BTC/USDC"}}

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

    async def test_paper_close_never_falls_back_to_the_analysis_price(self) -> None:
        position = make_position()
        strategy, _, persistence = _strategy(position, EXECUTOR_API_ENABLED=False)

        for invalid_quote in (None, float("nan"), float("inf"), 0.0, True):
            decision = await strategy._handle_existing_position(
                "CLOSE", "HIGH", None, None, 50500.0, position.symbol, "close", MarketConditions(), invalid_quote,
            )
            assert decision is None
            assert strategy.current_position is position
            assert strategy.take_paper_analysis_exit_reason() is None
        persistence.async_save_trade_decision.assert_not_awaited()

    def test_position_context_reports_progress_and_empty_state(self) -> None:

        position = make_position(stop_loss=51000.0, take_profit=48000.0, direction="SHORT")
        strategy, _, _ = _strategy(position)
        strategy.brain_service.get_dynamic_thresholds = MagicMock(return_value={})

        context = strategy.get_position_context(current_price=49500.0)
        progress_lines = [line for line in context.split("\n") if "progress" in line.lower()]

        assert "Current price progress: 25.0%" in context
        assert progress_lines[0] == "- Effective minimum progress: 20% of entry-to-TP (source: config)"
        assert "0.0%" not in context.split("## SL Tightening Policy")[1]
        assert "Tightening eligible: YES" in context
        assert "- Noise buffer: $250.00 minimum distance from entry for a tightening at breakeven or in profit" in context
        tight_target = make_position(stop_loss=51000.0, take_profit=49900.0, direction="SHORT", atr_at_entry=200.0)
        tight_strategy, _, _ = _strategy(
            tight_target, tightening_policy=StopLossTighteningPolicy(breakeven_progress=0.3)
        )
        near_context = tight_strategy.get_position_context(current_price=49960.0)
        assert "- Noise buffer: $50.00 minimum distance" in near_context
        assert "- Breakeven floor: requires both 30% progress and the Noise buffer" in near_context
        eligible_context = tight_strategy.get_position_context(current_price=49940.0)
        assert "- Breakeven floor: eligible at this snapshot for $50,000.00" in eligible_context
        assert "the bot rechecks both conditions using a fresh price before deciding" in eligible_context
        assert "- Stop Loss: $51,000.00" in eligible_context
        assert "- Execution proof: Unverified — do not assume exchange protection" in context
        assert "- Position Snapshot Price (ticker; position metrics only): $49,500.00" in context
        assert "- Unrealized P&L at Position Snapshot Price:" in context
        assert "- Remaining to TP: -1,500.00 USDT price move; +15.00 USDT gross P&L change" in context
        assert "- To bot SL: +1,500.00 USDT price move; -15.00 USDT gross P&L change" in context
        for snapshot in (48000.0, 47000.0):
            target_context = strategy.get_position_context(snapshot)
            assert "- Remaining to TP: reached or passed at snapshot; not a fill confirmation" in target_context
        for snapshot in (51000.0, 52000.0):
            stop_context = strategy.get_position_context(snapshot)
            assert "- To bot SL: reached or passed at snapshot; not a fill confirmation" in stop_context

        for snapshot in (None, 0.0, float("nan"), float("inf")):
            missing_context = strategy.get_position_context(snapshot)
            assert "- Position Snapshot Price (ticker; position metrics only):" not in missing_context
            assert "- Remaining to TP:" not in missing_context
            assert "- To bot SL:" not in missing_context
        flat_strategy, _, _ = _strategy()
        flat_context = flat_strategy.get_position_context(49500.0)
        assert "Status: None" in flat_context
        assert "- Remaining to TP:" not in flat_context
        assert "- To bot SL:" not in flat_context

    def test_position_context_reports_exchange_verified_proof(self) -> None:

        position = make_position(entry_price=50000.0, stop_loss=49000.0, take_profit=52000.0)
        strategy, _, _ = _strategy(position)
        strategy._last_reconciliation = LocalPositionReconciliation(
            state="open_executor_reported",
            symbol=position.symbol,
            checked_at=datetime.now(timezone.utc),
            detail="executor reports venue reconciliation verified and protection active",
            snapshot_token="token",
            evidence="executor_venue_verification",
            exchange_verified_at=datetime.now(timezone.utc),
        )

        context = strategy.get_position_context(current_price=50000.0)

        assert "- Execution proof: Exchange-verified (checked 0s ago) — protection active" in context
        assert "- Remaining to TP: +2,000.00 USDT price move; +20.00 USDT gross P&L change" in context
        assert "- To bot SL: -1,000.00 USDT price move; -10.00 USDT gross P&L change" in context

        position.stop_loss = 50500.0
        assert "- To bot SL: -500.00 USDT price move; -5.00 USDT gross P&L change" in strategy.get_position_context(51000.0)
        position.take_profit = float("nan")
        unavailable_tp = strategy.get_position_context(51000.0)
        assert "- Take Profit: N/A" in unavailable_tp
        assert "- Remaining to TP:" not in unavailable_tp
        assert "Current price progress:" not in unavailable_tp
        assert "- To bot SL: -500.00 USDT price move; -5.00 USDT gross P&L change" in unavailable_tp
        position.stop_loss = 0.0
        unavailable_sl = strategy.get_position_context(51000.0)
        assert "- Stop Loss: N/A" in unavailable_sl
        assert "- To bot SL:" not in unavailable_sl
        position.take_profit = 52000.0
        position.stop_loss = 49000.0
        position.size = 0.0
        no_size = strategy.get_position_context(51000.0)
        assert "- Quantity: N/A" in no_size
        assert "- Remaining to TP: +1,000.00 USDT price move" in no_size
        assert "- To bot SL: -2,000.00 USDT price move" in no_size
        assert "gross P&L change" not in no_size

    def test_position_context_reports_executor_reported_proof_as_not_exchange_verified(self) -> None:

        position = make_position(entry_price=50000.0, stop_loss=49000.0, take_profit=52000.0)
        strategy, _, _ = _strategy(position)
        strategy._last_reconciliation = LocalPositionReconciliation(
            state="open_executor_reported",
            symbol=position.symbol,
            checked_at=datetime.now(timezone.utc),
            detail="executor tracker reports the position open",
            snapshot_token="token",
            evidence="executor_position_tracker",
        )

        context = strategy.get_position_context(current_price=50000.0)

        assert "- Execution proof: Executor-reported (checked 0s ago) — NOT exchange-verified" in context

    @pytest.mark.parametrize(
        ("direction", "stop_loss", "take_profit", "new_stop_loss", "current_price", "expected_updated"),
        [
            pytest.param("LONG", 40000.0, 60000.0, 39000.0, 50500.0, True, id="long_widening_within_cap"),
            pytest.param("SHORT", 60000.0, 40000.0, 61000.0, 49500.0, True, id="short_widening_within_cap"),
            pytest.param("LONG", 40000.0, 60000.0, 1000.0, 50500.0, False, id="long_widening_beyond_cap"),
            pytest.param("SHORT", 60000.0, 40000.0, 99000.0, 49500.0, False, id="short_widening_beyond_cap"),
        ],
    )
    async def test_sl_widening_is_directional_and_capped(
        self,
        direction: str,
        stop_loss: float,
        take_profit: float,
        new_stop_loss: float,
        current_price: float,
        expected_updated: bool,
    ) -> None:

        position = make_position(direction=direction, stop_loss=stop_loss, take_profit=take_profit)
        strategy, logger, _ = _strategy(position)

        updated = await strategy._update_position_parameters(
            stop_loss=new_stop_loss, take_profit=None, current_price=current_price
        )

        assert updated is expected_updated
        widening_logs = [call.args[0] for call in logger.info.call_args_list if "Widening" in str(call.args[0])]
        if expected_updated:
            assert strategy.current_position.stop_loss == new_stop_loss
            assert widening_logs == [f"AI Widening Stop Loss for {direction}: $%s -> $%s (Risk Increased)"]
        else:
            assert strategy.current_position.stop_loss == stop_loss
            assert widening_logs == []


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

    @pytest.mark.parametrize(
        ("verdict", "expected"),
        [
            pytest.param("executed", True, id="executed"),
            pytest.param("blocked", False, id="blocked"),
            pytest.param("error", False, id="error"),
        ],
    )
    async def test_confirm_entry_reads_the_verdict_journal(
        self, tmp_path: Path, verdict: str, expected: bool
    ) -> None:

        journal = _journal(tmp_path, [json.dumps({"order_id": "order-abc", "verdict": verdict, "reason": "reported"})])
        strategy, logger, _ = _strategy(make_position())
        strategy.config = _verdict_config(journal)

        with _confirm_window(2):
            result = await strategy.confirm_entry_with_executor("BTC/USDC", order_id="order-abc")

        assert result is expected
        if verdict == "executed":
            assert logger.warning.call_args_list == []
        else:
            assert logger.warning.call_args.args[0] == "Executor verdict for %s: %s — entry was %s"

    async def test_confirm_entry_keeps_a_filled_entry_with_protection_error(
        self, tmp_path: Path
    ) -> None:
        journal = _journal(
            tmp_path,
            [json.dumps({
                "order_id": "order-abc",
                "verdict": "error",
                "state": "filled",
                "filled_quantity": 0.00698,
                "exposure_possible": True,
                "reason": "entry filled but protection unresolved",
            })],
        )
        strategy, logger, _ = _strategy(make_position())
        strategy.config = _verdict_config(journal)

        with _confirm_window(2):
            result = await strategy.confirm_entry_with_executor(
                "BTC/USDC", order_id="order-abc"
            )

        assert result is True
        assert logger.critical.call_args.args[0].startswith("Executor reported %s")

    async def test_confirm_entry_fails_open_without_a_verdict(self, tmp_path: Path) -> None:

        missing = tmp_path / "does_not_exist.jsonl"
        strategy, logger, _ = _strategy(make_position())
        strategy.config = _verdict_config(missing)

        with _confirm_window(2):
            result = await strategy.confirm_entry_with_executor("BTC/USDC", order_id="order-abc")

        assert result is True
        assert logger.warning.call_args.args == (
            "No executor verdict for %s after %d polls — keeping local position (fail-open)",
            "order-abc",
            2,
        )

    async def test_confirm_entry_fails_open_on_a_corrupt_journal(self, tmp_path: Path) -> None:

        journal = _journal(
            tmp_path,
            [json.dumps({"order_id": "order-abc", "verdict": "blocked", "reason": "Notional exceeds max"}), "truncated {"],
        )
        strategy, logger, _ = _strategy(make_position())
        strategy.config = _verdict_config(journal)

        with _confirm_window(2):
            result = await strategy.confirm_entry_with_executor("BTC/USDC", order_id="order-abc")

        assert result is True
        logger.warning.assert_any_call("Failed to read executor verdict journal at %s", journal)

    async def test_confirm_entry_polls_through_a_late_verdict(self, tmp_path: Path) -> None:

        journal = tmp_path / "executor_verdicts.jsonl"
        strategy, _, _ = _strategy(make_position())
        strategy.config = _verdict_config(journal)

        async def _write_late_verdict() -> None:
            await asyncio.sleep(0.005)
            journal.write_text(
                f"{json.dumps({'order_id': 'order-abc', 'verdict': 'executed', 'reason': ''})}\n",
                encoding="utf-8",
            )

        written = asyncio.create_task(_write_late_verdict())
        try:
            with _confirm_window(10, delay=0.002):
                assert await strategy.confirm_entry_with_executor("BTC/USDC", order_id="order-abc") is True
        finally:
            await written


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

    async def test_no_record_keeps_the_position_and_flags_the_divergence(self, tmp_path: Path) -> None:

        position = self._position()
        strategy, _, persistence = _strategy(
            position, EXECUTOR_EXIT_PATH=str(tmp_path / "missing.jsonl")
        )

        await strategy.book_executor_side_exit(
            position, MarketConditions(), "Executor confirmed flat"
        )

        persistence.async_save_trade_decision.assert_not_awaited()
        assert strategy.take_executor_side_exit_reason() is None
        divergence = strategy.take_state_divergence()
        assert divergence is not None and "no exit record" in divergence
        assert strategy.take_state_divergence() is None

    async def test_stale_record_does_not_close_the_position(self, tmp_path: Path) -> None:

        position = self._position()
        stale = self._entry(timestamp="2026-09-19T15:29:25.947000+00:00", exit_price=60000.0)
        strategy, _, persistence = _strategy(
            position, EXECUTOR_EXIT_PATH=str(self._journal(tmp_path, [stale]))
        )

        await strategy.book_executor_side_exit(
            position, MarketConditions(), "Executor confirmed flat"
        )

        persistence.async_save_trade_decision.assert_not_awaited()
        assert strategy.take_state_divergence() is not None

    async def test_unreadable_journal_keeps_the_position_without_raising(self, tmp_path: Path) -> None:

        path = tmp_path / "executor_exits.jsonl"
        path.write_text("{not json\n", encoding="utf-8")
        position = self._position()
        strategy, _, persistence = _strategy(position, EXECUTOR_EXIT_PATH=str(path))

        await strategy.book_executor_side_exit(
            position, MarketConditions(), "Executor confirmed flat"
        )

        persistence.async_save_trade_decision.assert_not_awaited()
        assert strategy.take_state_divergence() is not None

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

    def test_blocked_trade_metadata_drops_none_values(self, blocked_memory: VectorMemoryService) -> None:

        assert _store_block(blocked_memory, metadata={"extra_field": None}) is True
        assert "extra_field" not in blocked_memory.get_recent_blocked_trades(n=1)[0]

        assert (
            _store_block(
                blocked_memory,
                metadata={"custom_tag": "important", "nullable_field": None, "score": 42},
            )
            is True
        )
        result = blocked_memory.get_recent_blocked_trades(n=1)[0]
        assert result["custom_tag"] == "important"
        assert result["score"] == 42
        assert "nullable_field" not in result

    def test_blocked_trade_retrieval_order_limits_and_filters(self, blocked_memory: VectorMemoryService) -> None:

        for index in range(10):
            guard = "rr_minimum" if index % 2 == 0 else "sl_distance_max"
            assert _store_block(blocked_memory, guard_type=guard) is True
        assert blocked_memory.get_blocked_trade_count() == 10

        newest = blocked_memory.get_recent_blocked_trades(n=3)
        timestamps = [result["timestamp"] for result in newest]
        assert len(newest) == 3
        assert timestamps == sorted(timestamps, reverse=True)

        rejected = blocked_memory.get_recent_blocked_trades(n=10, guard_type="rr_minimum")
        assert len(rejected) == 5
        assert all(result["guard_type"] == "rr_minimum" for result in rejected)
        assert blocked_memory.get_recent_blocked_trades(n=10, guard_type="nonexistent") == []
        assert blocked_memory.get_recent_blocked_trades(n=10, max_age_hours=0) == []
        assert len(blocked_memory.get_recent_blocked_trades(n=10, max_age_hours=9999)) == 10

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

    def test_blocked_trade_empty_state(self, blocked_memory: VectorMemoryService) -> None:

        assert blocked_memory.get_blocked_trade_count() == 0
        assert blocked_memory.get_recent_blocked_trades(n=5) == []
        assert blocked_memory.get_blocked_trade_feedback() == ""


class TestExecutorProtectionVersionProbe:
    async def _version(self, body: Any) -> str | None:
        strategy, _, _ = _strategy(
            EXECUTOR_API_ENABLED=True,
            EXECUTOR_API_URL="http://127.0.0.1:9199/decision",
        )
        _probe_stub(strategy, body=body)
        return await strategy.executor_protection_version("BTC/USDT")

    @pytest.mark.parametrize(
        ("body", "expected"),
        [
            pytest.param({"open": True, "protection_version": 0}, "0", id="zero-is-a-value"),
            pytest.param({"open": True, "protection_version": 5}, "5", id="counter"),
            pytest.param(
                {"open": True, "protection_version": "7"}, "7", id="stringified-counter"
            ),
            pytest.param(
                {"open": True, "protection_revision": "rev-2"},
                "rev-2",
                id="legacy-alias-still-accepted",
            ),
            pytest.param({"open": True}, None, id="older-executor-without-the-field"),
            pytest.param({"open": True, "protection_version": None}, None, id="explicit-null"),
            pytest.param({"open": True, "protection_version": ""}, None, id="empty-string"),
        ],
    )
    async def test_the_revision_is_returned_verbatim_or_not_at_all(
        self, tmp_path: Path, body: Any, expected: str | None
    ) -> None:
        assert await self._version(body) == expected

    async def test_a_failed_query_is_not_a_revision(self, tmp_path: Path) -> None:
        strategy, _, _ = _strategy(
            EXECUTOR_API_ENABLED=True,
            EXECUTOR_API_URL="http://127.0.0.1:9199/decision",
        )
        _probe_stub(strategy, exc=RuntimeError("executor down"))

        assert await strategy.executor_protection_version("BTC/USDT") is None

    async def test_an_http_error_is_not_a_revision(self, tmp_path: Path) -> None:
        strategy, _, _ = _strategy(
            EXECUTOR_API_ENABLED=True,
            EXECUTOR_API_URL="http://127.0.0.1:9199/decision",
        )
        _probe_stub(strategy, status_code=503, body={"protection_version": 3})

        assert await strategy.executor_protection_version("BTC/USDT") is None

    async def test_the_query_asks_for_the_tracked_symbol(self, tmp_path: Path) -> None:

        position = make_position()
        strategy, _, _ = _strategy(
            position,
            EXECUTOR_API_ENABLED=True,
            EXECUTOR_API_URL="http://127.0.0.1:9199/decision",
        )
        client = _probe_stub(strategy, body={"open": True, "protection_version": 4})

        assert await strategy.executor_protection_version() == "4"
        call = client.get.await_args
        url, kwargs = call.args[0], call.kwargs
        assert url.endswith("/position"), url
        assert kwargs["params"] == {"symbol": position.symbol}

    async def test_a_disabled_integration_yields_no_revision(self, tmp_path: Path) -> None:
        strategy, _, _ = _strategy(EXECUTOR_API_ENABLED=False, EXECUTOR_API_URL="")

        assert await strategy.executor_protection_version("BTC/USDT") is None


class TestBookedFillQuantity:
    def test_a_quarter_size_divergence_is_booked_and_warned(self) -> None:

        position = make_position(size=0.01)

        booked, note = TradingStrategy._booked_quantity(position, 0.0125)

        assert booked == pytest.approx(0.0125)
        assert "WARNING" in note
        assert "0.01250000" in note and "0.01000000" in note

    def test_a_divergence_within_one_percent_is_booked_silently(self) -> None:
        position = make_position(size=0.01)

        booked, note = TradingStrategy._booked_quantity(position, 0.01005)

        assert booked == pytest.approx(0.01005)
        assert note == ""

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

    def test_closed_history_reports_entry_and_skips_update_rows(self) -> None:
        strategy, _, _ = _strategy(None)
        now = datetime.now(timezone.utc).isoformat()
        strategy.persistence = SimpleNamespace(
            sqlite_history=SimpleNamespace(query=lambda **_: [
                {"action": "CLOSE_SHORT", "timestamp": now, "price": 57.68},
                {"action": "UPDATE", "timestamp": now, "price": 57.84},
                {"action": "SELL", "timestamp": now, "price": 58.98},
            ])
        )
        history = strategy._get_last_closed_position_info()
        assert history is not None
        assert history.startswith("SHORT, entry $58.98, closed ")
        assert "at $57.68" in history
