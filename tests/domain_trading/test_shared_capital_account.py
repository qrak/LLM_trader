from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.managers.risk_manager import RiskManager
from src.trading.account import TradingAccountService
from src.trading.statistics import TradingStatisticsService
from src.trading.trading_strategy import TradingStrategy
from tests.conftest import (
    make_config,
    make_position,
    mock_brain,
    mock_extractor,
    mock_persistence,
    mock_statistics,
)


class FakePersistence:
    def __init__(self, history=None, position=None):
        self.history = list(history or [])
        self.position = position
        self.saved = []

    def load_trade_history(self, limit=None):
        return list(self.history)

    def load_position(self, *, strict=False):
        return self.position

    def load_statistics(self):
        from src.trading.statistics_calculator import TradingStatistics
        return TradingStatistics(initial_capital=10000.0, current_capital=10000.0)

    def save_statistics(self, stats):
        self.saved.append(stats)

    def save_trade_decision(self, decision):
        self.history.append(decision.to_dict())
        return len(self.history)


def trade_rows(symbol, entry_action, entry_price, exit_price, quantity, entry_at, exit_at):
    return [
        {
            "timestamp": entry_at,
            "symbol": symbol,
            "action": entry_action,
            "price": entry_price,
            "quantity": quantity,
            "quote_amount": entry_price * quantity,
            "position_size": 0.05,
            "execution_quality": {"eligible": True, "paper": False},
        },
        {
            "timestamp": exit_at,
            "symbol": symbol,
            "action": "CLOSE",
            "price": exit_price,
            "quantity": quantity,
            "fee": 0.0,
            "reasoning": "close",
            "execution_quality": {"eligible": True, "paper": False},
        },
    ]


def make_account(tmp_path, *, exchange="binance", market_type="spot", sandbox=False, capital=10000.0):
    return TradingAccountService(
        logger=SimpleNamespace(info=lambda *a, **k: None, warning=lambda *a, **k: None),
        exchange=exchange,
        market_type=market_type,
        sandbox=sandbox,
        initial_capital=capital,
    )


def test_shared_account_sums_realized_pnl_and_open_allocation(tmp_path):
    account = make_account(tmp_path)
    btc_history = trade_rows(
        "BTC/USDC", "BUY", 100.0, 110.0, 1.0,
        "2026-01-01T00:00:00+00:00", "2026-01-01T01:00:00+00:00",
    )
    eth_history = trade_rows(
        "ETH/USDC", "SELL", 200.0, 190.0, 1.0,
        "2026-01-01T00:30:00+00:00", "2026-01-01T02:00:00+00:00",
    )
    open_position = make_position(symbol="ETH/USDC", quote_amount=1500.0)
    btc = FakePersistence(btc_history)
    eth = FakePersistence(eth_history, open_position)
    account.register(market_id="btc", pair="BTC/USDC", timeframe="4h", provider="googleai", persistence=btc)
    account.register(market_id="eth", pair="ETH/USDC", timeframe="1h", provider="deepseek", persistence=eth)

    assert account.get_current_capital() == pytest.approx(10020.0)
    assert account.get_allocated_capital() == pytest.approx(1500.0)
    assert account.get_available_capital() == pytest.approx(8520.0)

    report = account.report()
    assert report["account"]["current_capital"] == pytest.approx(10020.0)
    assert report["account"]["realized_pnl_quote"] == pytest.approx(20.0)
    assert report["account"]["realized_pnl_pct"] == pytest.approx(0.2)
    assert report["account"]["allocated_quote"] == pytest.approx(1500.0)
    assert report["account"]["available_quote"] == pytest.approx(8520.0)
    assert report["account"]["open_positions"] == [{
        "pair": "ETH/USDC", "timeframe": "1h", "side": "LONG",
        "entry_price": 50000.0, "size": 0.01, "quote_amount": 1500.0, "size_pct": 0.0,
        "entry_fee": None, "paper": False,
    }]
    assert report["stats"]["total_trades"] == 2
    assert report["stats"]["total_pnl_quote"] == pytest.approx(20.0)
    assert report["stats"]["win_rate"] == pytest.approx(100.0)
    pairs = {row["pair"]: row for row in report["pairs"]}
    assert pairs["BTC/USDC"]["realized_pnl_quote"] == pytest.approx(10.0)
    assert pairs["ETH/USDC"]["realized_pnl_quote"] == pytest.approx(10.0)
    assert pairs["ETH/USDC"]["open_position"]["quote_amount"] == pytest.approx(1500.0)
    assert [point["value"] for point in report["equity"]] == [10000.0, 10010.0, 10020.0]
    assert [trade["pair"] for trade in report["trades"]] == ["ETH/USDC", "BTC/USDC"]
    latest = report["trades"][0]
    assert latest["quote_amount"] == pytest.approx(200.0)
    assert latest["capital_pct"] == pytest.approx(5.0)
    assert latest["quantity"] == pytest.approx(1.0)
    assert account.get_context().startswith("PERFORMANCE STATISTICS:")
    assert "Total P&L: $+20.00 (+0.20%)" in account.get_context()


def test_separate_groups_keep_separate_capital(tmp_path):
    spot_binance = make_account(tmp_path)
    futures_binance = make_account(tmp_path, market_type="futures")
    spot_kucoin = make_account(tmp_path, exchange="kucoin")
    history = trade_rows(
        "BTC/USDC", "BUY", 100.0, 110.0, 1.0,
        "2026-01-01T00:00:00+00:00", "2026-01-01T01:00:00+00:00",
    )
    spot_binance.register(market_id="btc", pair="BTC/USDC", timeframe="4h", persistence=FakePersistence(history))

    assert spot_binance.get_current_capital() == pytest.approx(10010.0)
    assert futures_binance.get_current_capital() == pytest.approx(10000.0)
    assert spot_kucoin.get_current_capital() == pytest.approx(10000.0)


def test_statistics_service_reads_and_recalculates_shared_account(tmp_path):
    account = make_account(tmp_path)
    btc_history = trade_rows(
        "BTC/USDC", "BUY", 100.0, 110.0, 1.0,
        "2026-01-01T00:00:00+00:00", "2026-01-01T01:00:00+00:00",
    )
    btc = FakePersistence(btc_history)
    eth = FakePersistence()
    logger = SimpleNamespace(info=lambda *a, **k: None, warning=lambda *a, **k: None)
    account.register(market_id="btc", pair="BTC/USDC", timeframe="4h", persistence=btc)
    account.register(market_id="eth", pair="ETH/USDC", timeframe="1h", persistence=eth, recalculate=False)
    btc_service = TradingStatisticsService(logger, btc, account=account)
    eth_service = TradingStatisticsService(logger, eth, account=account)

    assert btc_service.get_current_capital(10000.0) == pytest.approx(10010.0)
    assert eth_service.get_current_capital(10000.0) == pytest.approx(10010.0)
    assert "Total P&L: $+10.00 (+0.10%)" in eth_service.get_context()

    eth.history.extend(trade_rows(
        "ETH/USDC", "SELL", 200.0, 190.0, 1.0,
        "2026-01-01T02:00:00+00:00", "2026-01-01T03:00:00+00:00",
    ))
    eth_service.recalculate(10000.0)

    assert eth_service.statistics.total_trades == 1
    assert eth.saved[-1].total_trades == 1
    assert account.get_current_capital() == pytest.approx(10020.0)
    assert btc_service.get_current_capital(10000.0) == pytest.approx(10020.0)
    assert btc_service.get_context() == eth_service.get_context()
    assert "Total Trades: 2" in btc_service.get_context()


async def test_entry_is_clamped_and_rejected_when_shared_capital_unavailable():
    open_position = make_position(symbol="BTC/USDC", quote_amount=9500.0)
    account = make_account(None)
    account.register(
        market_id="btc", pair="BTC/USDC", timeframe="1h",
        persistence=FakePersistence(position=open_position),
    )
    config = make_config(
        CRYPTO_PAIR="BTC/USDC", TIMEFRAME="1h", MAX_POSITION_SIZE=0.10, MIN_RR_ENTRY=0.0, PAPER_MODE=False,
    )
    brain = mock_brain()
    brain.get_dynamic_thresholds.return_value = {"rr_borderline_min": 0.0}
    brain.vector_memory = SimpleNamespace(store_blocked_trade=lambda **kwargs: True)
    extractor = mock_extractor()
    statistics = mock_statistics()
    statistics.get_current_capital.return_value = 10000.0

    def strategy():
        return TradingStrategy(
            logger=MagicMock(),
            persistence=mock_persistence(),
            brain_service=brain,
            statistics_service=statistics,
            memory_service=MagicMock(),
            risk_manager=RiskManager(logger=MagicMock(), config=config),
            config=config,
            position_extractor=extractor,
            account=account,
        )

    from src.trading.data_models import MarketConditions
    clamped = strategy()
    decision = await clamped._open_new_position(
        signal="BUY", confidence="HIGH", stop_loss=95.0, take_profit=110.0,
        position_size=0.10, current_price=100.0, symbol="BTC/USDC", reasoning="test",
        market_conditions=MarketConditions(atr=0.5),
    )
    assert decision is not None and decision.action == "BUY"
    assert decision.quote_amount == pytest.approx(500.0)
    assert decision.quantity == pytest.approx(5.0)
    assert decision.position_size == pytest.approx(0.05)

    open_position.quote_amount = 10000.0
    blocked = strategy()
    decision = await blocked._open_new_position(
        signal="BUY", confidence="HIGH", stop_loss=95.0, take_profit=110.0,
        position_size=0.10, current_price=100.0, symbol="BTC/USDC", reasoning="test",
        market_conditions=MarketConditions(atr=0.5),
    )
    assert decision is not None and decision.action == "HOLD"
    assert "no available capital" in decision.reasoning
    assert blocked.current_position is None
