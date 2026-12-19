from __future__ import annotations

import math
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
