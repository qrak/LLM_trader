from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.config import loader
from src.trading.exit_monitor import ExitMonitor
from src.utils.timeframe_validator import TimeframeValidator
from tests.conftest import make_config, make_position
from tests.domain_brain.test_prompt_template import make_manager
from tests.domain_infra.test_config_propagation import write_config

NOW = datetime(2026, 12, 5, 21, 0, 0, tzinfo=timezone.utc)
OLD = NOW - timedelta(hours=1)


@pytest.mark.parametrize(
    ("period", "seconds"),
    [
        ("5s", 5),
        ("30s", 30),
        ("15m", 900),
        ("1h", 3600),
        ("4h", 14400),
        ("1d", 86400),
        ("1w", 604800),
    ],
)
def test_periods_parse_into_seconds(period, seconds) -> None:

    assert TimeframeValidator.parse_period_to_seconds(period) == seconds


def _load(tmp_path: Path, timeframe: str, interval: str) -> loader.Config:

    ini = write_config(tmp_path, timeframe, interval=interval)
    with patch.object(loader, "CONFIG_DIR", tmp_path), patch.object(loader, "CONFIG_FILES", ("config.ini",)), patch.object(
        loader, "KEYS_ENV_PATH", tmp_path / "missing.env"
    ), patch.dict(os.environ, {}, clear=True):
        return loader.Config()


def test_a_seconds_interval_loads(tmp_path: Path) -> None:

    config = _load(tmp_path, "4h", "30s")

    assert config.STOP_LOSS_CHECK_INTERVAL_SECONDS == 30
    assert config.TAKE_PROFIT_CHECK_INTERVAL_SECONDS == 30


def test_the_shortest_interval_is_five_seconds(tmp_path: Path) -> None:

    with pytest.raises(ValueError, match="shortest allowed interval is 5s"):
        _load(tmp_path, "4h", "4s")


def test_an_interval_longer_than_the_frame_is_still_rejected(tmp_path: Path) -> None:

    with pytest.raises(ValueError, match="must not be greater than timeframe"):
        _load(tmp_path, "1h", "2h")


def _monitor(interval: str = "10s", confirm: float = 0.0, logger=None) -> ExitMonitor:

    seconds = TimeframeValidator.parse_period_to_seconds(interval)
    config = make_config(
        STOP_LOSS_TYPE="hard",
        TAKE_PROFIT_TYPE="hard",
        STOP_LOSS_CHECK_INTERVAL=interval,
        TAKE_PROFIT_CHECK_INTERVAL=interval,
        STOP_LOSS_CHECK_INTERVAL_SECONDS=seconds,
        TAKE_PROFIT_CHECK_INTERVAL_SECONDS=seconds,
        STOP_LOSS_CONFIRM_SECONDS=confirm,
        TAKE_PROFIT_CONFIRM_SECONDS=confirm,
    )
    return ExitMonitor(config, "4h", 900, logger=logger)


def _due_state() -> dict:

    return {
        "last_stop_loss_check_at": OLD.isoformat(),
        "last_take_profit_check_at": OLD.isoformat(),
    }


def _strategy(close_reason: str = "stop_loss") -> MagicMock:

    strategy = MagicMock()
    strategy.current_position = make_position(
        direction="LONG", entry_price=100.0, stop_loss=95.0, take_profit=110.0
    )
    strategy.check_stop_loss = AsyncMock(return_value=close_reason)
    strategy.check_take_profit = AsyncMock(return_value=None)
    strategy.check_position = AsyncMock(return_value=close_reason)
    return strategy


async def test_a_seconds_interval_schedules_the_next_tick() -> None:

    monitor = _monitor("30s")
    state = {"last_stop_loss_check_at": (NOW - timedelta(seconds=20)).isoformat(),
             "last_take_profit_check_at": (NOW - timedelta(seconds=20)).isoformat(),
             "last_status_sent_at": (NOW - timedelta(seconds=20)).isoformat()}

    assert monitor.seconds_until_next_tick(state, NOW) == pytest.approx(10.0)


async def test_without_confirmation_the_first_breach_closes() -> None:

    monitor = _monitor("10s", confirm=0.0)
    strategy = _strategy()
    state = {
        "last_stop_loss_check_at": OLD.isoformat(),
        "last_take_profit_check_at": NOW.isoformat(),
    }

    reason, _ = await monitor.check_hard_exits(strategy, 94.0, NOW, state, MagicMock())

    assert reason == "stop_loss"
    strategy.check_stop_loss.assert_awaited_once_with(94.0)


async def test_a_spike_is_ignored_until_the_level_holds_long_enough() -> None:

    monitor = _monitor("10s", confirm=60.0)
    strategy = _strategy()

    reason, _ = await monitor.check_hard_exits(strategy, 94.0, NOW, _due_state(), MagicMock())
    assert reason is None
    strategy.check_stop_loss.assert_not_awaited()

    for elapsed in range(10, 60, 10):
        reason, _ = await monitor.check_hard_exits(
            strategy, 94.0, NOW + timedelta(seconds=elapsed), _due_state(), MagicMock()
        )
        assert reason is None

    reason, _ = await monitor.check_hard_exits(
        strategy, 94.0, NOW + timedelta(seconds=60), _due_state(), MagicMock()
    )
    assert reason == "stop_loss"
    strategy.check_stop_loss.assert_awaited_once_with(94.0)


async def test_a_breach_that_clears_rearms_from_scratch() -> None:

    monitor = _monitor("10s", confirm=60.0)
    strategy = _strategy()

    await monitor.check_hard_exits(strategy, 94.0, NOW, _due_state(), MagicMock())
    await monitor.check_hard_exits(strategy, 100.0, NOW + timedelta(seconds=10), _due_state(), MagicMock())

    reason, _ = await monitor.check_hard_exits(
        strategy, 94.0, NOW + timedelta(seconds=20), _due_state(), MagicMock()
    )
    assert reason is None, "the timer restarted, 60 s have not passed"

    for elapsed in range(30, 80, 10):
        reason, _ = await monitor.check_hard_exits(
            strategy, 94.0, NOW + timedelta(seconds=elapsed), _due_state(), MagicMock()
        )
        assert reason is None

    reason, _ = await monitor.check_hard_exits(
        strategy, 94.0, NOW + timedelta(seconds=80), _due_state(), MagicMock()
    )
    assert reason == "stop_loss"


async def test_confirmation_drops_after_missing_quote_or_missed_poll() -> None:
    for inject_missing_quote in (False, True):
        monitor = _monitor("10s", confirm=20.0)
        strategy = _strategy()
        await monitor.check_hard_exits(strategy, 94.0, NOW, _due_state(), MagicMock())
        if inject_missing_quote:
            for invalid in (None, float("nan"), 0.0, float("inf"), True):
                reason, stamps = await monitor.check_hard_exits(
                    strategy, invalid, NOW + timedelta(seconds=10), _due_state(), MagicMock()
                )
                assert reason is None and stamps == {
                    "last_stop_loss_check_at": NOW + timedelta(seconds=10),
                    "last_take_profit_check_at": NOW + timedelta(seconds=10),
                }
        for elapsed in (20, 30):
            reason, _ = await monitor.check_hard_exits(
                strategy, 94.0, NOW + timedelta(seconds=elapsed), _due_state(), MagicMock()
            )
            assert reason is None
        strategy.check_stop_loss.assert_not_awaited()
        reason, _ = await monitor.check_hard_exits(
            strategy, 94.0, NOW + timedelta(seconds=40), _due_state(), MagicMock()
        )
        assert reason == "stop_loss"


async def test_the_prompt_reports_a_seconds_interval() -> None:

    manager = make_manager(make_config(
        EXECUTOR_API_ENABLED=False,
        STOP_LOSS_TYPE="hard",
        TAKE_PROFIT_TYPE="hard",
        STOP_LOSS_CHECK_INTERVAL="30s",
        TAKE_PROFIT_CHECK_INTERVAL="30s",
    ))

    guidance = manager._build_exit_execution_guidance("4h")

    assert "executor" not in guidance.lower()
    assert "every 30s" in guidance
