from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from src.logger.logger import Logger
from src.trading.data_models import ClosedTradeResult
from src.trading.statistics_calculator import StatisticsCalculator, TradingStatistics
from src.utils.data_utils import serialize_for_json

if TYPE_CHECKING:
    from src.managers.persistence_manager import PersistenceManager


@dataclass(slots=True)
class AccountMember:
    market_id: str
    pair: str
    timeframe: str
    provider: str
    active: bool
    persistence: PersistenceManager
    profile: str = "default"


class TradingAccountService:
    def __init__(
        self,
        logger: Logger,
        *,
        exchange: str,
        market_type: str,
        sandbox: bool,
        initial_capital: float,
        profile: str = "default",
    ) -> None:
        self.logger = logger
        self.exchange = exchange
        self.market_type = market_type
        self.sandbox = bool(sandbox)
        self.initial_capital = float(initial_capital)
        self.profile = profile
        self._members: dict[str, AccountMember] = {}
        self._market_statistics: dict[str, TradingStatistics] = {}
        self._equity: list[dict[str, Any]] = []
        self._closed_trades: list[dict[str, Any]] = []
        self.entry_lock = asyncio.Lock()
        self.statistics = TradingStatistics(
            initial_capital=self.initial_capital,
            current_capital=self.initial_capital,
        )

    def register(
        self,
        *,
        market_id: str,
        pair: str,
        timeframe: str,
        provider: str = "",
        persistence: PersistenceManager,
        active: bool = True,
        recalculate: bool = True,
        profile: str = "default",
    ) -> None:
        self._members[market_id] = AccountMember(
            market_id=market_id,
            pair=pair,
            timeframe=timeframe,
            provider=provider,
            active=active,
            persistence=persistence,
            profile=profile,
        )
        if recalculate:
            self.recalculate()

    @staticmethod
    def _parse_time(value: Any) -> datetime | None:
        if not value:
            return None
        try:
            parsed = datetime.fromisoformat(str(value))
        except ValueError:
            return None
        if parsed.tzinfo is None:
            return parsed.replace(tzinfo=UTC)
        return parsed.astimezone(UTC)

    @staticmethod
    def _time_text(value: Any) -> str | None:
        parsed = TradingAccountService._parse_time(value)
        return parsed.isoformat() if parsed is not None else None

    def recalculate(self, initial_capital: float | None = None) -> None:
        if initial_capital is not None:
            candidate = float(initial_capital)
            if math.isfinite(candidate):
                self.initial_capital = candidate
        market_statistics: dict[str, TradingStatistics] = {}
        entries: list[tuple[datetime, int, ClosedTradeResult, AccountMember]] = []
        order = 0
        for member in self._members.values():
            history = member.persistence.load_trade_history(limit=None)
            scan = StatisticsCalculator.scan_closed_trades(history, self.logger.warning)
            market_statistics[member.market_id] = StatisticsCalculator.calculate_from_closed_trades(
                scan.trades, self.initial_capital
            )
            for trade in scan.trades:
                exit_dt = self._parse_time(trade.exit_time) or datetime.min.replace(tzinfo=UTC)
                entries.append((exit_dt, order, trade, member))
                order += 1
        entries.sort(key=lambda item: (item[0], item[1]))
        combined = StatisticsCalculator.calculate_from_closed_trades(
            [item[2] for item in entries], self.initial_capital
        )
        baseline_time: datetime | None = None
        for _, _, trade, _member in entries:
            for candidate in (self._parse_time(trade.entry_time), self._parse_time(trade.exit_time)):
                if candidate is not None and (baseline_time is None or candidate < baseline_time):
                    baseline_time = candidate
        equity: list[dict[str, Any]] = []
        if baseline_time is not None:
            equity.append({
                "time": baseline_time.isoformat(),
                "value": round(self.initial_capital, 2),
                "pnl_quote": 0.0,
                "pair": None,
            })
        running = self.initial_capital
        closed_trades: list[dict[str, Any]] = []
        for exit_dt, _, trade, member in entries:
            running += trade.pnl_quote
            exit_time = self._time_text(trade.exit_time) or exit_dt.isoformat()
            entry_time = self._time_text(trade.entry_time)
            equity.append({
                "time": exit_time,
                "value": round(running, 2),
                "pnl_quote": round(trade.pnl_quote, 2),
                "pair": member.pair,
                "timeframe": member.timeframe,
                "direction": trade.direction,
            })
            closed_trades.append({
                "time": exit_time,
                "entry_time": entry_time,
                "pair": member.pair,
                "timeframe": member.timeframe,
                "provider": member.provider,
                "direction": trade.direction,
                "entry_price": trade.entry_price,
                "exit_price": trade.exit_price,
                "quantity": trade.quantity,
                "quote_amount": round(trade.quote_amount, 2),
                "capital_pct": round(trade.position_size * 100, 2),
                "pnl_quote": trade.pnl_quote,
                "pnl_pct": trade.pnl_pct,
            })
        self.statistics = combined
        self._market_statistics = market_statistics
        self._equity = equity
        self._closed_trades = list(reversed(closed_trades))

    def get_current_capital(self) -> float:
        if self.statistics.total_trades == 0:
            return self.initial_capital
        return self.statistics.current_capital

    def statistics_dict(self) -> dict[str, Any]:
        return serialize_for_json({**self.statistics.to_dict(), **self._history_metrics()})

    def _history_metrics(self) -> dict[str, Any]:
        trades = self._closed_trades
        if not trades:
            return {
                "equity_peak": None,
                "best_trade_usd": None,
                "worst_trade_usd": None,
                "avg_trade_usd": None,
                "avg_trade_duration_seconds": None,
                "first_entry_at": None,
                "last_exit_at": None,
                "trading_span_seconds": None,
                "exposure_pct": None,
            }
        pnl = [float(row.get("pnl_quote") or 0.0) for row in trades]
        temporal_valid = True
        entries: list[datetime] = []
        exits: list[datetime] = []
        durations: list[float] = []
        intervals: list[tuple[datetime, datetime]] = []
        for row in trades:
            entry = self._parse_time(row.get("entry_time"))
            exit_at = self._parse_time(row.get("time"))
            if (
                entry is None
                or exit_at is None
                or entry.year <= 1
                or exit_at.year <= 1
                or exit_at < entry
            ):
                temporal_valid = False
                continue
            entries.append(entry)
            exits.append(exit_at)
            durations.append((exit_at - entry).total_seconds())
            intervals.append((entry, exit_at))
        first_entry = min(entries) if temporal_valid and entries else None
        last_exit = max(exits) if temporal_valid and exits else None
        trading_span = (
            (last_exit - first_entry).total_seconds()
            if first_entry is not None and last_exit is not None and last_exit >= first_entry
            else None
        )
        exposure = None
        if trading_span and trading_span > 0 and intervals and temporal_valid:
            intervals.sort(key=lambda pair: pair[0])
            covered = 0.0
            start, end = intervals[0]
            for next_start, next_end in intervals[1:]:
                if next_start <= end:
                    end = max(end, next_end)
                else:
                    covered += (end - start).total_seconds()
                    start, end = next_start, next_end
            covered += (end - start).total_seconds()
            exposure = round(min(100.0, covered / trading_span * 100.0), 2)
        equity_peak = None
        if self._equity:
            equity_peak = max(self.initial_capital, max(float(point["value"]) for point in self._equity))
        return {
            "equity_peak": equity_peak,
            "best_trade_usd": max(pnl),
            "worst_trade_usd": min(pnl),
            "avg_trade_usd": math.fsum(pnl) / len(pnl),
            "avg_trade_duration_seconds": (
                round(math.fsum(durations) / len(durations), 2) if temporal_valid and durations else None
            ),
            "first_entry_at": first_entry.isoformat() if first_entry is not None else None,
            "last_exit_at": last_exit.isoformat() if last_exit is not None else None,
            "trading_span_seconds": round(trading_span, 2) if trading_span is not None else None,
            "exposure_pct": exposure,
        }

    def get_context(self) -> str:
        return StatisticsCalculator.format_context(self.statistics)

    def equity_curve(self) -> list[dict[str, Any]]:
        return [dict(point) for point in self._equity]

    def recent_trades(self, limit: int = 25) -> list[dict[str, Any]]:
        return [dict(trade) for trade in self._closed_trades[:limit]]

    def _position_summary(self, member: AccountMember, *, strict: bool = False) -> dict[str, Any] | None:
        position = member.persistence.load_position(strict=strict)
        if position is None:
            return None
        return {
            "side": position.direction,
            "entry_price": position.entry_price,
            "size": position.size,
            "quote_amount": position.quote_amount,
            "size_pct": position.size_pct,
            "entry_fee": position.entry_fee,
            "paper": bool(position.paper),
        }

    def get_allocated_capital(self) -> float:
        allocated = 0.0
        for member in self._members.values():
            position = member.persistence.load_position()
            if position is None:
                continue
            amount = float(position.quote_amount or 0.0)
            if not math.isfinite(amount) or amount <= 0:
                amount = float(position.entry_price) * float(position.size)
            if math.isfinite(amount) and amount > 0:
                allocated += amount
        return allocated

    def open_positions(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for member in self._members.values():
            summary = self._position_summary(member, strict=True)
            if summary is None:
                continue
            amount = float(summary.get("quote_amount") or 0.0)
            if not math.isfinite(amount) or amount <= 0:
                amount = float(summary.get("entry_price") or 0.0) * float(summary.get("size") or 0.0)
            if not math.isfinite(amount) or amount <= 0:
                continue
            rows.append({
                "market_id": member.market_id,
                "pair": member.pair,
                "timeframe": member.timeframe,
                "side": summary["side"],
                "quote_amount": amount,
                "paper": summary["paper"],
            })
        return rows

    def daily_realized_pnl(self, now: datetime | None = None) -> float:
        day = (now or datetime.now(UTC)).astimezone(UTC).date()
        total = 0.0
        for trade in self._closed_trades:
            closed_at = self._parse_time(trade.get("time"))
            if closed_at is not None and closed_at.date() == day:
                total += float(trade.get("pnl_quote") or 0.0)
        return total

    def consecutive_losses(self) -> int:
        streak = 0
        for trade in self._closed_trades:
            pnl = float(trade.get("pnl_quote") or 0.0)
            if pnl >= 0:
                break
            streak += 1
        return streak

    def latest_closed_trade_time(self) -> datetime | None:
        if not self._closed_trades:
            return None
        return self._parse_time(self._closed_trades[0].get("time"))

    def get_available_capital(self) -> float:
        return self.get_current_capital() - self.get_allocated_capital()

    def report(self) -> dict[str, Any]:
        current = self.get_current_capital()
        allocated = self.get_allocated_capital()
        pairs: list[dict[str, Any]] = []
        open_positions: list[dict[str, Any]] = []
        for member in self._members.values():
            stats = self._market_statistics.get(member.market_id)
            if stats is None:
                stats = TradingStatistics(
                    initial_capital=self.initial_capital,
                    current_capital=self.initial_capital,
                )
            position = self._position_summary(member)
            if position is not None:
                open_positions.append({
                    "pair": member.pair,
                    "timeframe": member.timeframe,
                    **position,
                })
            pairs.append({
                "market_id": member.market_id,
                "pair": member.pair,
                "timeframe": member.timeframe,
                "profile": member.profile,
                "provider": member.provider,
                "exchange": self.exchange,
                "active": member.active,
                "trades": stats.total_trades,
                "winning_trades": stats.winning_trades,
                "losing_trades": stats.losing_trades,
                "win_rate": stats.win_rate,
                "realized_pnl_quote": stats.total_pnl_quote,
                "realized_pnl_pct": stats.total_pnl_pct,
                "profit_factor": stats.profit_factor if math.isfinite(stats.profit_factor) else None,
                "avg_trade_pct": stats.avg_trade_pct,
                "open_position": position,
            })
        pnl_quote = current - self.initial_capital
        pnl_pct = (pnl_quote / self.initial_capital) * 100 if self.initial_capital > 0 else 0.0
        payload = {
            "generated_at": datetime.now(UTC).isoformat(),
            "account": {
                "exchange": self.exchange,
                "market_type": self.market_type,
                "sandbox": self.sandbox,
                "initial_capital": self.initial_capital,
                "current_capital": current,
                "realized_pnl_quote": pnl_quote,
                "realized_pnl_pct": pnl_pct,
                "allocated_quote": allocated,
                "available_quote": current - allocated,
                "open_positions": open_positions,
            },
            "stats": {
                **self.statistics_dict(),
                "gross_profit_quote": math.fsum(max(0.0, row["pnl_quote"]) for row in self._closed_trades),
                "gross_loss_quote": math.fsum(max(0.0, -row["pnl_quote"]) for row in self._closed_trades),
            },
            "pairs": pairs,
            "equity": self.equity_curve(),
            "trades": self.recent_trades(),
        }
        return serialize_for_json(payload)
