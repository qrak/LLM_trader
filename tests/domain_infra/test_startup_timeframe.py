from datetime import UTC, datetime
from unittest.mock import AsyncMock, Mock, patch

import pytest

from src.app import CryptoTradingBot


@pytest.mark.asyncio
@pytest.mark.parametrize("offset, delay, forced", [(-4740, 4742, False), (0, 2, False), (-4740, 4742, True)])
async def test_first_cycle_waits_for_close(offset, delay, forced):
    close = datetime(2026, 12, 31, 12, tzinfo=UTC)
    bot = object.__new__(CryptoTradingBot)
    bot.logger = bot.market_analyzer = bot.exit_monitor = Mock()
    bot.persistence = Mock()
    bot.persistence.get_last_analysis_time.return_value = None
    bot.trading_strategy = Mock(current_position=None)
    bot.dashboard_state = AsyncMock()
    bot._await_exchange_connectivity = AsyncMock(return_value=(Mock(), "binance"))
    bot._start_market_stream = AsyncMock()
    bot._fetch_current_ticker = AsyncMock()
    bot._interruptible_sleep = AsyncMock(return_value=forced)

    def stop(*args, **kwargs):
        bot.running = False

    bot._execute_trading_check = AsyncMock(side_effect=stop)
    with patch("src.app.time.time", return_value=close.timestamp() + offset):
        await bot.run("BTC/USDC", "4h")
    bot.dashboard_state.update_next_check.assert_awaited_once_with(close)
    bot._interruptible_sleep.assert_awaited_once_with(delay)
    bot._execute_trading_check.assert_awaited_once_with(1, force_news_update=not forced, is_candle_close=not forced)
