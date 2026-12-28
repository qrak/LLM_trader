import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.managers.risk_manager import RiskManager
from src.trading.data_models import MarketConditions
from src.trading.guards.configured_symbol import ConfiguredSymbolGuard
from src.trading.guards.pipeline import GuardPipeline
from src.trading.portfolio_risk import PortfolioRiskPolicy
from src.trading.trading_strategy import TradingStrategy
from tests.conftest import (
    make_config,
    mock_brain,
    mock_extractor,
    mock_persistence,
    mock_statistics,
)


def account_stub(*, capital=10000.0, positions=None, daily_pnl=0.0, streak=0, latest=None):
    account = MagicMock()
    account.get_current_capital.return_value = capital
    account.open_positions.return_value = list(positions or [])
    account.daily_realized_pnl.return_value = daily_pnl
    account.consecutive_losses.return_value = streak
    account.latest_closed_trade_time.return_value = latest
    return account


def intent(direction="LONG"):
    return SimpleNamespace(direction=direction)


def risk(quote_amount=100.0):
    return SimpleNamespace(quote_amount=quote_amount)


def test_policy_passes_when_every_limit_is_within_bounds():
    result = PortfolioRiskPolicy().check(
        intent(), risk(), account_stub(), make_config(), now=datetime(2026, 12, 20, tzinfo=timezone.utc),
    )
    assert result.passed is True


def test_policy_blocks_daily_loss_at_the_configured_fraction():
    now = datetime(2026, 12, 20, tzinfo=timezone.utc)
    result = PortfolioRiskPolicy().check(
        intent(), risk(), account_stub(daily_pnl=-200.0), make_config(), now=now,
    )
    assert result.passed is False
    assert result.guard_name == "portfolio_daily_loss"


def test_policy_blocks_projected_exposure_above_the_cap():
    account = account_stub(positions=[{"side": "LONG", "quote_amount": 2400.0}])
    result = PortfolioRiskPolicy().check(
        intent(), risk(quote_amount=200.0), account, make_config(
            MAX_SAME_DIRECTION_POSITIONS=0, MAX_PORTFOLIO_EXPOSURE_PCT=0.25,
        ),
    )
    assert result.passed is False
    assert result.guard_name == "portfolio_exposure"


def test_policy_blocks_open_position_limit_before_same_direction_and_exposure():
    positions = [{"side": "LONG", "quote_amount": 100.0} for _ in range(3)]
    result = PortfolioRiskPolicy().check(intent(), risk(), account_stub(positions=positions), make_config())
    assert result.passed is False
    assert result.guard_name == "portfolio_open_positions"


def test_policy_blocks_same_direction_limit():
    positions = [{"side": "LONG", "quote_amount": 100.0} for _ in range(2)]
    result = PortfolioRiskPolicy().check(
        intent("LONG"), risk(), account_stub(positions=positions),
        make_config(MAX_OPEN_POSITIONS=5, MAX_SAME_DIRECTION_POSITIONS=2),
    )
    assert result.passed is False
    assert result.guard_name == "portfolio_same_direction"


def test_policy_blocks_loss_streak_during_cooldown_and_allows_after_it():
    now = datetime(2026, 12, 20, 12, tzinfo=timezone.utc)
    policy = PortfolioRiskPolicy()
    config = make_config()
    blocked = policy.check(
        intent(), risk(), account_stub(streak=3, latest=now - timedelta(hours=1)), config, now=now,
    )
    assert blocked.passed is False
    assert blocked.guard_name == "portfolio_loss_streak"
    allowed = policy.check(
        intent(), risk(), account_stub(streak=3, latest=now - timedelta(hours=5)), config, now=now,
    )
    assert allowed.passed is True


def test_loss_streak_state_reports_active_expired_disabled_and_unreadable():
    now = datetime(2026, 12, 20, 12, tzinfo=timezone.utc)
    policy = PortfolioRiskPolicy()
    config = make_config()

    active = policy.loss_streak_state(
        account_stub(streak=3, latest=now - timedelta(hours=1)), config, now=now,
    )
    assert active.available is True and active.active is True
    assert active.streak == 3 and active.limit == 3
    assert active.cooldown_expires_at == now + timedelta(hours=3)
    assert active.reason == "3 consecutive losses; cooldown 4h not elapsed"

    expired = policy.loss_streak_state(
        account_stub(streak=3, latest=now - timedelta(hours=5)), config, now=now,
    )
    assert expired.available is True and expired.active is False
    assert expired.cooldown_expires_at < now

    disabled = policy.loss_streak_state(
        account_stub(streak=7, latest=now), make_config(LOSS_STREAK_LIMIT=0), now=now,
    )
    assert disabled.available is True and disabled.active is False
    assert disabled.limit == 0

    unreadable = account_stub()
    unreadable.consecutive_losses.side_effect = RuntimeError("account broken")
    failed = policy.loss_streak_state(unreadable, config, now=now)
    assert failed.available is False and failed.active is False


def test_policy_zero_limits_disable_checks_and_account_errors_fail_closed():
    config = make_config(
        MAX_DAILY_LOSS_PCT=0.0,
        MAX_PORTFOLIO_EXPOSURE_PCT=0.0,
        MAX_OPEN_POSITIONS=0,
        MAX_SAME_DIRECTION_POSITIONS=0,
        LOSS_STREAK_LIMIT=0,
    )
    result = PortfolioRiskPolicy().check(
        intent(), risk(), account_stub(
            positions=[{"side": "LONG", "quote_amount": 9000.0}], daily_pnl=-6000.0, streak=5,
        ),
        config,
    )
    assert result.passed is True
    broken = account_stub()
    broken.get_current_capital.side_effect = RuntimeError("account unavailable")
    failed = PortfolioRiskPolicy().check(intent(), risk(), broken, make_config())
    assert failed.passed is False
    assert failed.guard_name == "portfolio_unavailable"


def test_policy_blocks_when_account_is_missing():
    result = PortfolioRiskPolicy().check(intent(), risk(), None, make_config())
    assert result.passed is False
    assert result.guard_name == "portfolio_unavailable"


def test_policy_allows_missing_or_null_member_position_files(tmp_path):
    from src.managers.persistence_manager import PersistenceManager
    from src.trading.account import TradingAccountService

    for content in (None, "null"):
        btc_dir = tmp_path / f"btc-{content}"
        eth_dir = tmp_path / f"eth-{content}"
        persisters = [
            PersistenceManager(MagicMock(), data_dir=str(btc_dir)),
            PersistenceManager(MagicMock(), data_dir=str(eth_dir)),
        ]
        if content is not None:
            (eth_dir / "positions.json").write_text(content, encoding="utf-8")
        account = TradingAccountService(
            logger=MagicMock(), exchange="binance", market_type="spot", sandbox=False,
            initial_capital=10000.0,
        )
        account.register(
            market_id="btc", pair="BTC/USDC", timeframe="1h",
            persistence=persisters[0], recalculate=False,
        )
        account.register(
            market_id="eth", pair="ETH/USDC", timeframe="1h",
            persistence=persisters[1], recalculate=False,
        )
        result = PortfolioRiskPolicy().check(intent(), risk(), account, make_config())
        assert result.passed is True


def test_unreadable_member_position_blocks_entries_but_keeps_tolerant_read(tmp_path):
    from src.managers.persistence_manager import PersistenceManager
    from src.trading.account import TradingAccountService

    btc = PersistenceManager(MagicMock(), data_dir=str(tmp_path / "btc"))
    eth_dir = tmp_path / "eth"
    eth = PersistenceManager(MagicMock(), data_dir=str(eth_dir))
    (eth_dir / "positions.json").write_text("{broken", encoding="utf-8")
    account = TradingAccountService(
        logger=MagicMock(), exchange="binance", market_type="spot", sandbox=False,
        initial_capital=10000.0,
    )
    account.register(market_id="btc", pair="BTC/USDC", timeframe="1h", persistence=btc, recalculate=False)
    account.register(market_id="eth", pair="ETH/USDC", timeframe="1h", persistence=eth, recalculate=False)
    config = make_config(
        MAX_DAILY_LOSS_PCT=0.0,
        MAX_PORTFOLIO_EXPOSURE_PCT=0.0,
        MAX_OPEN_POSITIONS=0,
        MAX_SAME_DIRECTION_POSITIONS=0,
        LOSS_STREAK_LIMIT=0,
    )

    result = PortfolioRiskPolicy().check(intent(), risk(), account, config)

    assert result.passed is False
    assert result.guard_name == "portfolio_unavailable"
    assert eth.load_position() is None


def test_shared_account_open_positions_and_loss_methods_aggregate_members():
    from src.trading.account import TradingAccountService

    class Persistence:
        def __init__(self, history=None, position=None):
            self.history = list(history or [])
            self.position = position

        def load_trade_history(self, limit=None):
            return list(self.history)

        def load_position(self, *, strict=False):
            return self.position

    class Position:
        direction = "LONG"
        entry_price = 100.0
        size = 2.0
        quote_amount = 200.0
        size_pct = 0.02
        entry_fee = 0.2
        paper = True

    now = datetime(2026, 12, 20, 12, tzinfo=timezone.utc)
    history = [
        {"timestamp": "2026-12-20T10:00:00+00:00", "symbol": "BTC/USDC", "action": "BUY",
         "price": 100.0, "quantity": 1.0, "quote_amount": 100.0,
         "execution_quality": {"eligible": True, "paper": True}},
        {"timestamp": "2026-12-20T11:00:00+00:00", "symbol": "BTC/USDC", "action": "CLOSE",
         "price": 90.0, "quantity": 1.0, "fee": 0.0, "reasoning": "close",
         "execution_quality": {"eligible": True, "paper": True}},
    ]
    account = TradingAccountService(
        logger=MagicMock(), exchange="binance", market_type="spot", sandbox=False, initial_capital=10000.0,
    )
    account.register(market_id="btc", pair="BTC/USDC", timeframe="1h", persistence=Persistence(history))
    account.register(
        market_id="eth", pair="ETH/USDC", timeframe="1h",
        persistence=Persistence(position=Position()), recalculate=False,
    )
    assert account.open_positions() == [{
        "market_id": "eth", "pair": "ETH/USDC", "timeframe": "1h", "side": "LONG",
        "quote_amount": 200.0, "paper": True,
    }]
    assert account.daily_realized_pnl(now) == pytest.approx(-10.0)
    assert account.consecutive_losses() == 1
    assert account.latest_closed_trade_time() == datetime(2026, 12, 20, 11, tzinfo=timezone.utc)


async def test_portfolio_block_returns_hold_and_stores_guard_event_without_frictions():
    config = make_config(MIN_RR_ENTRY=0.0)
    account = account_stub(positions=[], daily_pnl=-300.0)
    brain = mock_brain()
    brain.get_dynamic_thresholds.return_value = {"rr_borderline_min": 0.0}
    brain.vector_memory = MagicMock()
    extractor = mock_extractor()
    extractor.extract_trading_info.return_value = ("BUY", "HIGH", 95.0, 110.0, 0.05, "setup")
    extractor.validate_signal.return_value = True
    statistics = mock_statistics()
    statistics.get_current_capital.return_value = 10000.0
    strategy = TradingStrategy(
        logger=MagicMock(),
        persistence=mock_persistence(),
        brain_service=brain,
        statistics_service=statistics,
        memory_service=MagicMock(),
        risk_manager=RiskManager(logger=MagicMock(), config=config),
        config=config,
        position_extractor=extractor,
        account=account,
        portfolio_risk_policy=PortfolioRiskPolicy(),
    )
    decision = await strategy._open_new_position(
        signal="BUY", confidence="HIGH", stop_loss=95.0, take_profit=110.0,
        position_size=0.05, current_price=100.0, symbol="BTC/USDC", reasoning="setup",
        market_conditions=MarketConditions(atr=0.5),
    )
    assert decision is not None and decision.action == "HOLD"
    assert "portfolio_daily_loss" in decision.reasoning
    stored = brain.vector_memory.store_guard_rejection.call_args.kwargs
    assert stored["guard_type"] == "portfolio_daily_loss"
    brain.vector_memory.store_blocked_trade.assert_not_called()


async def test_concurrent_entries_respect_the_shared_position_limit():
    class SharedAccount:
        exchange = "binance"
        market_type = "spot"

        def __init__(self) -> None:
            self.entry_lock = asyncio.Lock()
            self.positions: list[dict] = []

        def get_current_capital(self) -> float:
            return 10000.0

        def open_positions(self) -> list[dict]:
            return list(self.positions)

        def daily_realized_pnl(self, _now=None) -> float:
            return 0.0

        def consecutive_losses(self) -> int:
            return 0

        def latest_closed_trade_time(self):
            return None

        def get_allocated_capital(self) -> float:
            return sum(float(p["quote_amount"]) for p in self.positions)

        def get_available_capital(self) -> float:
            return self.get_current_capital() - self.get_allocated_capital()

    account = SharedAccount()
    config = make_config(
        MIN_RR_ENTRY=0.0, MAX_OPEN_POSITIONS=1, MAX_SAME_DIRECTION_POSITIONS=0,
        MAX_PORTFOLIO_EXPOSURE_PCT=0.0, MAX_DAILY_LOSS_PCT=0.0, LOSS_STREAK_LIMIT=0,
    )

    def make_strategy() -> TradingStrategy:
        brain = mock_brain()
        brain.get_dynamic_thresholds.return_value = {"rr_borderline_min": 0.0}
        brain.vector_memory = MagicMock()
        extractor = mock_extractor()
        extractor.extract_trading_info.return_value = ("BUY", "HIGH", 95.0, 110.0, 0.05, "setup")
        extractor.validate_signal.return_value = True
        statistics = mock_statistics()
        statistics.get_current_capital.return_value = 10000.0
        persistence = mock_persistence()

        async def save_position(position, *_args, **_kwargs):
            await asyncio.sleep(0)
            if position is not None:
                account.positions.append({
                    "side": position.direction,
                    "quote_amount": position.quote_amount,
                })

        persistence.async_save_position = AsyncMock(side_effect=save_position)
        return TradingStrategy(
            logger=MagicMock(), persistence=persistence, brain_service=brain,
            statistics_service=statistics, memory_service=MagicMock(),
            risk_manager=RiskManager(logger=MagicMock(), config=config), config=config,
            position_extractor=extractor, account=account,
            portfolio_risk_policy=PortfolioRiskPolicy(),
        )

    strategies = [make_strategy(), make_strategy()]
    decisions = await asyncio.gather(*[
        strategy._open_new_position(
            "BUY", "HIGH", 95.0, 110.0, 0.05, 100.0, "BTC/USDC", "setup", MarketConditions(atr=0.5),
        )
        for strategy in strategies
    ])

    assert sorted(decision.action for decision in decisions) == ["BUY", "HOLD"]
    assert len(account.positions) == 1
    blocked = next(decision for decision in decisions if decision.action == "HOLD")
    assert "portfolio_open_positions" in blocked.reasoning


async def test_guard_pipeline_rejection_is_recorded_by_the_caller():
    config = make_config(MIN_RR_ENTRY=0.0, CRYPTO_PAIR="BTC/USDC")
    brain = mock_brain()
    brain.vector_memory = MagicMock()
    extractor = mock_extractor()
    extractor.validate_signal.return_value = True
    strategy = TradingStrategy(
        logger=MagicMock(),
        persistence=mock_persistence(),
        brain_service=brain,
        statistics_service=mock_statistics(),
        memory_service=MagicMock(),
        risk_manager=RiskManager(logger=MagicMock(), config=config),
        config=config,
        position_extractor=extractor,
        guard_pipeline=GuardPipeline([ConfiguredSymbolGuard()]),
    )
    decision = await strategy._open_new_position(
        signal="BUY", confidence="HIGH", stop_loss=95.0, take_profit=110.0,
        position_size=0.05, current_price=100.0, symbol="ETH/USDC", reasoning="setup",
        market_conditions=MarketConditions(atr=0.5),
    )
    assert decision is not None and decision.action == "HOLD"
    stored = brain.vector_memory.store_guard_rejection.call_args.kwargs
    assert stored["guard_type"] == "configured_symbol"
