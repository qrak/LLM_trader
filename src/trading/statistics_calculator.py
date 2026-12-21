

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np

from src.trading.data_models import (
    ENTRY_SIGNALS,
    EXIT_SIGNALS,
    LONG_ENTRY_SIGNALS,
    ClosedTradeResult,
    closed_trade_is_eligible,
    is_paper_execution,
    paper_pnl_after_fees,
    recorded_fees,
)
from src.utils.data_utils import SerializableMixin


@dataclass(slots=True)
class ClosedTradeScan:
    trades: list[ClosedTradeResult] = field(default_factory=list)
    excluded_trades: int = 0


@dataclass(slots=True)
class TradingStatistics(SerializableMixin):
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    win_rate: float = 0.0
    total_pnl_pct: float = 0.0
    total_pnl_quote: float = 0.0
    initial_capital: float = 10000.0
    current_capital: float = 10000.0
    avg_trade_pct: float = 0.0
    best_trade_pct: float = 0.0
    worst_trade_pct: float = 0.0
    max_drawdown_pct: float = 0.0
    avg_drawdown_pct: float = 0.0
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    profit_factor: float = 0.0
    last_updated: datetime = field(default_factory=datetime.now)


class StatisticsCalculator:
    @staticmethod
    def calculate_from_history(
        trade_history: list[dict[str, Any]],
        initial_capital: float = 10000.0,
        warn: Callable[[str], None] | None = None,
    ) -> TradingStatistics:

        trades = StatisticsCalculator.scan_closed_trades(trade_history, warn).trades
        return StatisticsCalculator.calculate_from_closed_trades(trades, initial_capital)

    @staticmethod
    def calculate_from_closed_trades(
        trades: list[ClosedTradeResult],
        initial_capital: float = 10000.0,
    ) -> TradingStatistics:

        if not trades:
            return TradingStatistics(initial_capital=initial_capital, current_capital=initial_capital)

        pnl_percentages = np.array([t.pnl_pct for t in trades])
        pnl_amounts = np.array([t.pnl_quote for t in trades])

        total_trades = len(trades)
        winning_trades = int(np.sum(pnl_percentages > 0))
        losing_trades = int(np.sum(pnl_percentages < 0))

        win_rate = (winning_trades / total_trades * 100) if total_trades > 0 else 0.0

        total_pnl_quote = float(np.sum(pnl_amounts))
        total_pnl_pct = (total_pnl_quote / initial_capital) * 100 if initial_capital > 0 else 0.0

        sum_trade_pct = float(np.sum(pnl_percentages))
        avg_trade_pct = sum_trade_pct / total_trades if total_trades > 0 else 0.0
        best_trade_pct = float(np.max(pnl_percentages)) if total_trades > 0 else 0.0
        worst_trade_pct = float(np.min(pnl_percentages)) if total_trades > 0 else 0.0

        equity_curve = np.zeros(len(pnl_amounts) + 1)
        equity_curve[0] = initial_capital
        equity_curve[1:] = np.cumsum(pnl_amounts) + initial_capital

        max_dd, avg_dd = StatisticsCalculator._calculate_drawdowns(equity_curve)

        sharpe = StatisticsCalculator._calculate_sharpe_ratio(pnl_percentages)
        sortino = StatisticsCalculator._calculate_sortino_ratio(pnl_percentages)
        profit_factor = StatisticsCalculator._calculate_profit_factor(pnl_amounts)

        current_capital = initial_capital + total_pnl_quote

        return TradingStatistics(
            total_trades=total_trades,
            winning_trades=winning_trades,
            losing_trades=losing_trades,
            win_rate=win_rate,
            total_pnl_pct=total_pnl_pct,
            total_pnl_quote=total_pnl_quote,
            initial_capital=initial_capital,
            current_capital=current_capital,
            avg_trade_pct=avg_trade_pct,
            best_trade_pct=best_trade_pct,
            worst_trade_pct=worst_trade_pct,
            max_drawdown_pct=max_dd,
            avg_drawdown_pct=avg_dd,
            sharpe_ratio=sharpe,
            sortino_ratio=sortino,
            profit_factor=profit_factor,
            last_updated=datetime.now(timezone.utc),
        )

    @staticmethod
    def format_context(stats: TradingStatistics) -> str:

        if stats.total_trades == 0:
            return ""

        lines = [
            "PERFORMANCE STATISTICS:",
            f"- Total Trades: {stats.total_trades} (Win Rate: {stats.win_rate:.1f}%)",
            f"- Avg Trade: {stats.avg_trade_pct:+.2f}% | Best: {stats.best_trade_pct:+.2f}% | Worst: {stats.worst_trade_pct:+.2f}%",
            f"- Total P&L: ${stats.total_pnl_quote:+,.2f} ({stats.total_pnl_pct:+.2f}%)",
            f"- Max Drawdown: {stats.max_drawdown_pct:.2f}%",
        ]

        if math.isfinite(stats.sharpe_ratio) and math.isfinite(stats.sortino_ratio):
            lines.append(f"- Sharpe Ratio: {stats.sharpe_ratio:.2f} | Sortino: {stats.sortino_ratio:.2f}")
        elif math.isfinite(stats.sharpe_ratio):
            lines.append(f"- Sharpe Ratio: {stats.sharpe_ratio:.2f}")

        if stats.profit_factor > 0 and stats.profit_factor != float("inf"):
            lines.append(f"- Profit Factor: {stats.profit_factor:.2f}")

        return "\n".join(lines)

    @staticmethod
    def _extract_closed_trades(trade_history: list[dict[str, Any]]) -> list[ClosedTradeResult]:

        return StatisticsCalculator.scan_closed_trades(trade_history).trades

    @staticmethod
    def scan_closed_trades(
        trade_history: list[dict[str, Any]], warn: Callable[[str], None] | None = None,
    ) -> ClosedTradeScan:

        scan = ClosedTradeScan()
        open_position: dict[str, Any] | None = None
        for trade in trade_history:
            action = trade.get("action", "").upper()
            if action in ENTRY_SIGNALS:
                if open_position is not None and warn is not None:
                    warn(f"Trade statistics: entry {trade.get('id')} replaced unmatched entry {open_position.get('id')}")
                open_position = trade
            elif action in EXIT_SIGNALS:
                if open_position is None:
                    if warn is not None:
                        warn(f"Trade statistics: ignored close {trade.get('id')} without an entry")
                    continue
                if not closed_trade_is_eligible(
                        open_position.get("execution_quality"),
                        trade.get("execution_quality"),
                        str(trade.get("reasoning") or "")):
                    scan.excluded_trades += 1
                    open_position = None
                    continue
                entry_price = open_position.get("price", 0)
                exit_price = trade.get("price", 0)
                quantity = open_position.get("quantity", 0) or 0.0
                filled = trade.get("quantity") or 0.0
                if filled > 0 and abs(filled - quantity) > max(1e-9, quantity * 0.01):
                    quantity = filled
                quote_amount = open_position.get("quote_amount", 0) or 0.0
                if not StatisticsCalculator._is_positive_price(entry_price):
                    scan.excluded_trades += 1
                    open_position = None
                    continue
                if not StatisticsCalculator._is_positive_price(exit_price):
                    if warn is not None:
                        warn(f"Trade statistics: close {trade.get('id')} has no usable exit price {exit_price!r}")
                    scan.excluded_trades += 1
                    open_position = None
                    continue
                if quote_amount <= 0 and quantity > 0:
                    quote_amount = quantity * entry_price
                is_long = open_position.get("action", "").upper() in LONG_ENTRY_SIGNALS
                price_move = exit_price - entry_price if is_long else entry_price - exit_price
                pnl_pct = (price_move / entry_price) * 100
                pnl_quote = price_move * quantity if quantity > 0 else pnl_pct / 100 * quote_amount
                if is_paper_execution(trade.get("execution_quality")):
                    notional = quantity * entry_price if quantity > 0 else quote_amount
                    pnl_pct, pnl_quote = paper_pnl_after_fees(
                        pnl_pct, pnl_quote, notional, recorded_fees(open_position.get("fee"), trade.get("fee")),
                    )
                scan.trades.append(ClosedTradeResult(
                    entry_price=entry_price,
                    exit_price=exit_price,
                    pnl_pct=pnl_pct,
                    pnl_quote=pnl_quote,
                    quantity=quantity,
                    direction="LONG" if is_long else "SHORT",
                    entry_time=str(open_position.get("timestamp") or "") or None,
                    exit_time=str(trade.get("timestamp") or "") or None,
                    quote_amount=float(quote_amount or 0.0),
                    position_size=float(open_position.get("position_size") or 0.0),
                ))
                open_position = None
        return scan

    @staticmethod
    def _is_positive_price(price: Any) -> bool:

        return isinstance(price, (int, float)) and not isinstance(price, bool) and math.isfinite(price) and price > 0

    @staticmethod
    def _calculate_drawdowns(equity_curve: np.ndarray) -> tuple:

        if len(equity_curve) < 2:
            return 0.0, 0.0

        peaks = np.maximum.accumulate(equity_curve)

        with np.errstate(divide="ignore", invalid="ignore"):
            drawdowns = np.where(peaks > 0, (equity_curve - peaks) / peaks * 100, 0.0)

        max_dd = float(np.min(drawdowns)) if len(drawdowns) > 0 else 0.0

        negative_dds = drawdowns[drawdowns < 0]
        avg_dd = float(np.mean(negative_dds)) if len(negative_dds) > 0 else 0.0

        return max_dd, avg_dd

    @staticmethod
    def _calculate_sharpe_ratio(
        returns: np.ndarray,
        risk_free_rate: float = 0.0
    ) -> float:

        if len(returns) < 2:
            return 0.0

        mean_return = np.mean(returns)
        std_dev = np.std(returns)

        if np.isclose(std_dev, 0):
            return 0.0

        sharpe = (mean_return - risk_free_rate) / std_dev
        return round(float(sharpe), 2)

    @staticmethod
    def _calculate_sortino_ratio(
        returns: np.ndarray,
        risk_free_rate: float = 0.0
    ) -> float:

        if len(returns) < 2:
            return 0.0

        mean_return = np.mean(returns)

        negative_returns = np.minimum(returns, 0)
        downside_deviation = np.sqrt(np.mean(negative_returns ** 2))

        if np.isclose(downside_deviation, 0):
            return float("inf") if mean_return > 0 else 0.0

        sortino = (mean_return - risk_free_rate) / downside_deviation
        return round(float(sortino), 2)

    @staticmethod
    def _calculate_profit_factor(pnl_amounts: np.ndarray) -> float:

        gross_profit = np.sum(pnl_amounts[pnl_amounts > 0])
        gross_loss = abs(np.sum(pnl_amounts[pnl_amounts < 0]))

        if gross_loss == 0:
            return float("inf") if gross_profit > 0 else 0.0

        return round(float(gross_profit / gross_loss), 2)
