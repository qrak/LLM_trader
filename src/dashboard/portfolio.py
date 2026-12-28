from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

from src.trading.data_models import paper_pnl_after_fees, recorded_fees


class PortfolioProjection:
    def __init__(self, fee_rates: dict[str, float]):
        self._fee_rates = fee_rates

    @staticmethod
    def _finite(value: Any) -> float | None:
        if value is None or isinstance(value, bool):
            return None
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            return None
        return parsed if math.isfinite(parsed) else None

    @staticmethod
    def _parse_timestamp(value: Any) -> datetime | None:
        if not value:
            return None
        try:
            parsed = datetime.fromisoformat(str(value))
        except (TypeError, ValueError):
            return None
        return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)

    @staticmethod
    def _combined_max_drawdown(reports: Sequence[dict[str, Any]], initial_total: float) -> float | None:
        starts: list[float] = []
        events: list[tuple[datetime, int, float]] = []
        for index, report in enumerate(reports):
            account = report.get("account") or {}
            starts.append(PortfolioProjection._finite(account.get("initial_capital")) or 0.0)
            points = report.get("equity")
            if not isinstance(points, list):
                continue
            for point in points:
                if not isinstance(point, dict):
                    continue
                stamp = PortfolioProjection._parse_timestamp(point.get("time"))
                value = PortfolioProjection._finite(point.get("value"))
                if stamp is not None and value is not None:
                    events.append((stamp, index, value))
        if not events:
            drawdowns = []
            for report in reports:
                value = PortfolioProjection._finite((report.get("stats") or {}).get("max_drawdown_pct"))
                if value is not None:
                    drawdowns.append(value)
            return min(drawdowns) if drawdowns else None
        events.sort(key=lambda item: item[0])
        current = list(starts)
        peak = initial_total
        worst = 0.0
        position = 0
        while position < len(events):
            stamp = events[position][0]
            while position < len(events) and events[position][0] == stamp:
                _, index, value = events[position]
                current[index] = value
                position += 1
            total = math.fsum(current)
            peak = max(peak, total)
            if peak > 0:
                worst = min(worst, (total - peak) / peak * 100)
        return worst

    @staticmethod
    def merge_reports(reports: Sequence[dict[str, Any]]) -> dict[str, Any]:
        if not reports:
            raise RuntimeError("account report unavailable")
        if len(reports) == 1:
            return reports[0]
        accounts = [report["account"] for report in reports]
        initial = math.fsum(account["initial_capital"] for account in accounts)
        current = math.fsum(account["current_capital"] for account in accounts)
        allocated = math.fsum(account["allocated_quote"] for account in accounts)
        realized = current - initial
        stats = [report["stats"] for report in reports]
        closed = sum(item["total_trades"] for item in stats)
        wins = sum(item["winning_trades"] for item in stats)
        profit = math.fsum(item["gross_profit_quote"] for item in stats if item["total_trades"])
        loss = math.fsum(item["gross_loss_quote"] for item in stats if item["total_trades"])
        return {
            "generated_at": max(report["generated_at"] for report in reports),
            "account": {
                "initial_capital": initial,
                "current_capital": current,
                "realized_pnl_quote": realized,
                "realized_pnl_pct": realized / initial * 100 if initial > 0 else None,
                "allocated_quote": allocated,
                "available_quote": current - allocated,
            },
            "stats": {
                "total_trades": closed,
                "win_rate": wins / closed * 100 if closed else None,
                "profit_factor": round(profit / loss, 2) if loss else None,
                "max_drawdown_pct": PortfolioProjection._combined_max_drawdown(reports, initial),
            },
            "pairs": [pair for report in reports for pair in report["pairs"]],
        }

    def _open_pnl(self, market_id: str, position: dict[str, Any], price: float) -> tuple[float, float] | None:
        entry = self._finite(position.get("entry_price"))
        size = self._finite(position.get("size"))
        if entry is None or size is None or entry <= 0 or size == 0:
            return None
        direction = str(position.get("side") or "").upper()
        gross = (price - entry) * size if direction == "LONG" else (entry - price) * size
        notional = abs(size) * entry
        if notional <= 0:
            return None
        gross_pct = gross / notional * 100
        entry_fee = position.get("entry_fee")
        if not (position.get("paper") or entry_fee is not None):
            return gross, gross_pct
        exit_fee = abs(size) * price * self._fee_rates.get(market_id, 0.0)
        fees = recorded_fees(entry_fee, exit_fee)
        net_pct, net_quote = paper_pnl_after_fees(gross_pct, gross, notional, fees)
        return net_quote, net_pct

    def build(
        self,
        report: dict[str, Any],
        quotes: dict[str, dict[str, Any]],
        costs_total: float | None = None,
        profiles: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        account = report.get("account") or {}
        stats = report.get("stats") or {}
        rows: list[dict[str, Any]] = []
        priced_allocated = 0.0
        unrealized_quote = 0.0
        priced_count = 0
        unpriced_count = 0
        stale = False
        as_of: str | None = None

        for pair in report.get("pairs") or []:
            market_id = str(pair.get("market_id") or "")
            quote = quotes.get(market_id) or {}
            price = self._finite(quote.get("price"))
            price_at = quote.get("price_at")
            position = pair.get("open_position") if isinstance(pair.get("open_position"), dict) else None
            allocation = None
            if position is not None:
                quote_amount = self._finite(position.get("quote_amount"))
                entry = self._finite(position.get("entry_price"))
                size = self._finite(position.get("size"))
                if quote_amount is not None and quote_amount > 0:
                    allocation = quote_amount
                elif entry is not None and size is not None:
                    allocation = abs(entry * size)
            unrealized = None
            unrealized_pct = None
            priced = False
            row_stale = bool(quote.get("stale")) if price is not None else False
            if position is not None:
                if price is not None:
                    valuation = self._open_pnl(market_id, position, price)
                    if valuation is not None:
                        unrealized, unrealized_pct = valuation
                        priced = True
                        priced_count += 1
                        unrealized_quote += unrealized
                        priced_allocated += allocation or 0.0
                        if price_at and (as_of is None or str(price_at) < as_of):
                            as_of = str(price_at)
                        stale = stale or row_stale
                if not priced:
                    unpriced_count += 1
            trades = int(pair.get("trades") or 0)
            rows.append({
                "market_id": market_id,
                "pair": pair.get("pair"),
                "timeframe": pair.get("timeframe"),
                "exchange": pair.get("exchange"),
                "provider": pair.get("provider"),
                "strategy_profile": pair.get("profile")
                or pair.get("strategy_profile")
                or (profiles or {}).get(market_id, "default"),
                "active": pair.get("active", True),
                "open": position is not None,
                "side": position.get("side") if position is not None else None,
                "entry_price": position.get("entry_price") if position is not None else None,
                "size": position.get("size") if position is not None else None,
                "allocated_quote": allocation,
                "live_price": price,
                "price_at": price_at,
                "stale": row_stale,
                "priced": priced,
                "unrealized_pnl_quote": unrealized,
                "unrealized_pnl_pct": unrealized_pct,
                "realized_pnl_quote": pair.get("realized_pnl_quote"),
                "realized_pnl_pct": pair.get("realized_pnl_pct"),
                "trades": trades,
                "win_rate": pair.get("win_rate") if trades else None,
                "next_check_utc": quote.get("next_check_utc"),
            })

        rows.sort(key=lambda row: 0 if row["open"] else 1)
        open_count = sum(1 for row in rows if row["open"])
        total_unrealized = unrealized_quote if priced_count else None
        total_unrealized_pct = (
            unrealized_quote / priced_allocated * 100
            if priced_count and priced_allocated > 0
            else None
        )
        current_capital = self._finite(account.get("current_capital")) or 0.0
        initial_capital = self._finite(account.get("initial_capital")) or 0.0
        equity = current_capital + unrealized_quote if unpriced_count == 0 else None
        total_return_pct = (
            (equity - initial_capital) / initial_capital * 100
            if equity is not None and initial_capital > 0
            else None
        )
        closed = int(stats.get("total_trades") or 0)
        profit_factor = self._finite(stats.get("profit_factor")) if closed else None
        drawdown = self._finite(stats.get("max_drawdown_pct")) if closed else None
        costs = self._finite(costs_total)
        return {
            "generated_at": report.get("generated_at"),
            "as_of": as_of,
            "stale": stale,
            "open_count": open_count,
            "unpriced_count": unpriced_count,
            "totals": {
                "initial_capital": initial_capital,
                "current_capital": current_capital,
                "realized_pnl_quote": account.get("realized_pnl_quote"),
                "realized_pnl_pct": account.get("realized_pnl_pct"),
                "unrealized_pnl_quote": total_unrealized,
                "unrealized_pnl_pct": total_unrealized_pct,
                "equity_quote": equity,
                "total_return_pct": total_return_pct,
                "allocated_quote": account.get("allocated_quote"),
                "available_quote": account.get("available_quote"),
                "closed_trades": closed,
                "win_rate": stats.get("win_rate") if closed else None,
                "profit_factor": profit_factor,
                "max_drawdown_pct": drawdown,
                "model_spend": costs,
                "market_count": len(rows),
            },
            "markets": rows,
        }
