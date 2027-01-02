
import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import APIRouter

from src.dashboard.dashboard_state import PRICE_CHART_CACHE_PREFIX
from src.managers.cycle_metrics import DEFAULT_RELATIVE_PATH, load_cycles, summarize
from src.trading.data_models import ENTRY_SIGNALS, EXIT_SIGNALS, LONG_ENTRY_SIGNALS
from src.trading.statistics_calculator import StatisticsCalculator, TradingStatistics
from src.utils.timeframe_validator import TimeframeValidator

PRICE_CHART_DAYS = {"1h": 30, "4h": 90, "1d": 365}
PRICE_CHART_FALLBACK_TIMEFRAME = "1d"
PRICE_CHART_ERROR_TTL_SECONDS = 10.0


class PerformanceRouter:
    def __init__(self, config, logger, dashboard_state, persistence=None, exchange_manager=None, account=None):
        self.router = APIRouter(prefix="/api/performance", tags=["performance"])
        self.config = config
        self.logger = logger
        self.dashboard_state = dashboard_state
        self.persistence = persistence
        self.exchange_manager = exchange_manager
        self.account = account
        self._price_chart_tasks: dict[str, asyncio.Task[dict[str, Any]]] = {}

        self.router.add_api_route("/history", self.get_performance_history, methods=["GET"])
        self.router.add_api_route("/stats", self.get_statistics, methods=["GET"])
        self.router.add_api_route("/account", self.get_account_report, methods=["GET"])
        self.router.add_api_route("/cycles", self.get_cycle_metrics, methods=["GET"])
        self.router.add_api_route("/price", self.get_price_chart, methods=["GET"])

    async def get_cycle_metrics(self, days: int = 1) -> dict[str, Any]:

        if self.persistence is None:
            return summarize([], days=days)
        path = Path(self.persistence.data_dir) / DEFAULT_RELATIVE_PATH
        records = await asyncio.to_thread(load_cycles, path)
        return summarize(records, days=days)

    def _load_json_file(self, file_path: Path) -> dict[str, Any]:

        with open(file_path, encoding="utf-8") as f:
            return json.load(f)

    @staticmethod
    def _timestamp_ms(value: Any) -> int | None:

        if value is None:
            return None
        if isinstance(value, (int, float)):
            return int(value)
        try:
            parsed = datetime.fromisoformat(str(value))
        except (TypeError, ValueError):
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        return int(parsed.timestamp() * 1000)

    def _default_statistics(self) -> dict[str, Any]:

        initial_capital = self.config.DEMO_QUOTE_CAPITAL
        return TradingStatistics(
            initial_capital=initial_capital,
            current_capital=initial_capital,
        ).to_dict()

    @staticmethod
    def _pair_trades(trades: list) -> list[dict[str, Any]]:

        pairs: list[dict[str, Any]] = []
        entry: dict | None = None
        row: dict[str, Any] | None = None
        for trade in trades:
            action = trade.get("action", "").upper()
            if action in ENTRY_SIGNALS:
                if row is not None:
                    pairs.append(row)
                entry = trade
                row = {
                    "entry_time": trade.get("timestamp"),
                    "entry_price": trade.get("price"),
                    "entry_action": trade.get("action", ""),
                    "side": "LONG" if action in LONG_ENTRY_SIGNALS else "SHORT",
                    "exit_time": None,
                    "exit_price": None,
                    "exit_action": "",
                    "close_reason": "",
                    "pnl_pct": None,
                    "pnl_quote": 0.0,
                }
                continue
            if action in EXIT_SIGNALS and row is not None and entry is not None:
                closed_trades = StatisticsCalculator._extract_closed_trades([entry, trade])
                closed = closed_trades[0] if closed_trades else None
                row.update({
                    "side": closed.direction if closed else row["side"],
                    "exit_time": trade.get("timestamp"),
                    "exit_price": trade.get("price"),
                    "exit_action": action,
                    "close_reason": trade.get("close_reason") or "",
                    "pnl_pct": closed.pnl_pct if closed else None,
                    "pnl_quote": closed.pnl_quote if closed else 0.0,
                })
                pairs.append(row)
                entry = None
                row = None
        if row is not None:
            pairs.append(row)
        return pairs

    def _process_trade_history(self, trades: list, stats: dict[str, Any]) -> list:

        equity_curve = []
        initial_capital = stats.get("initial_capital")
        if initial_capital is None:
            initial_capital = (
                self.account.initial_capital
                if self.account is not None
                else float(self.config.DEMO_QUOTE_CAPITAL)
            )
        initial_capital = float(initial_capital)
        running_capital = initial_capital
        for pair in self._pair_trades(trades):
            equity_curve.append({
                "time": pair["entry_time"],
                "value": round(running_capital, 2),
                "action": pair["entry_action"],
                "price": pair["entry_price"],
            })
            if pair["exit_time"] is None:
                continue
            if pair["pnl_quote"]:
                running_capital += pair["pnl_quote"]
            elif pair["pnl_pct"] is not None:
                running_capital += running_capital * pair["pnl_pct"] / 100
            equity_curve.append({
                "time": pair["exit_time"],
                "value": round(running_capital, 2),
                "action": pair["exit_action"],
                "price": pair["exit_price"],
            })
        return equity_curve

    async def get_performance_history(self) -> dict[str, Any]:

        if self.account is not None:
            return {
                "history": self.account.equity_curve(),
                "stats": self.account.statistics_dict(),
            }
        cached = self.dashboard_state.get_cached("performance_history", ttl_seconds=60.0)
        if cached:
            return cached
        data_dir = self.config.DATA_DIR
        stats_file = Path(data_dir) / "trading" / "statistics.json"
        equity_curve = []
        stats = self._default_statistics()
        if stats_file.exists():
            try:
                stats = await asyncio.to_thread(self._load_json_file, stats_file)
            except Exception:
                self.logger.error("Failed to load stats file", exc_info=True)  # noqa: G201
        if self.persistence:
            try:
                trades = await asyncio.to_thread(self.persistence.load_trade_history)
                equity_curve = await asyncio.to_thread(self._process_trade_history, trades, stats)
            except Exception:
                self.logger.error("Failed to process trade history", exc_info=True)  # noqa: G201
                return {"error": "Failed to load trade history"}
        result = {
            "history": equity_curve,
            "stats": stats
        }
        self.dashboard_state.set_cached("performance_history", result)
        return result

    async def get_statistics(self) -> dict[str, Any]:

        if self.account is not None:
            return self.account.statistics_dict()
        cached = self.dashboard_state.get_cached("statistics", ttl_seconds=60.0)
        if cached:
            return cached
        data_dir = self.config.DATA_DIR
        stats_file = Path(data_dir) / "trading" / "statistics.json"
        if stats_file.exists():
            try:
                result = await asyncio.to_thread(self._load_json_file, stats_file)
                self.dashboard_state.set_cached("statistics", result)
                return result
            except Exception:
                self.logger.error("Failed to load statistics", exc_info=True)  # noqa: G201
                return {"error": "Failed to load stats"}
        result = self._default_statistics()
        self.dashboard_state.set_cached("statistics", result)
        return result

    async def get_account_report(self) -> dict[str, Any]:

        if self.account is not None:
            return self.account.report()
        stats = await self.get_statistics()
        if "error" in stats:
            return stats
        initial = float(self.config.DEMO_QUOTE_CAPITAL)
        current = float(stats.get("current_capital", initial)) if isinstance(stats.get("current_capital"), (int, float)) else initial
        pnl_quote = current - initial
        pnl_pct = (pnl_quote / initial) * 100 if initial > 0 else 0.0
        try:
            exchange = self.config.MARKET.exchange
        except (AttributeError, RuntimeError):
            exchange = ""
        return {
            "generated_at": datetime.now(UTC).isoformat(),
            "account": {
                "exchange": exchange,
                "market_type": str(self.config.MARKET_TYPE),
                "sandbox": bool(self.config.EXCHANGE_SANDBOX),
                "initial_capital": initial,
                "current_capital": current,
                "realized_pnl_quote": pnl_quote,
                "realized_pnl_pct": pnl_pct,
                "allocated_quote": 0.0,
                "available_quote": current,
                "open_positions": [],
            },
            "stats": stats,
            "pairs": [],
            "equity": [],
            "trades": [],
        }

    @staticmethod
    def _candle_count(timeframe: str) -> int:

        return TimeframeValidator.get_candle_limit_for_days(timeframe, PRICE_CHART_DAYS[timeframe])

    def _chart_timeframe(self, requested: str | None) -> str:

        if requested in PRICE_CHART_DAYS:
            return requested
        configured = self.config.TIMEFRAME.lower()
        return configured if configured in PRICE_CHART_DAYS else PRICE_CHART_FALLBACK_TIMEFRAME

    async def _load_candles(self, symbol: str, timeframe: str) -> tuple[list[dict[str, float]], str]:

        if self.exchange_manager is None:
            return [], "Exchange manager not available"
        count = self._candle_count(timeframe)
        try:
            exchange = await self.exchange_manager.find_symbol_on(self.config.MARKET.exchange, symbol)
            if exchange is None:
                return [], f"No exchange lists {symbol}"
            raw = await exchange.fetch_ohlcv(symbol, timeframe, limit=count)
        except Exception:
            self.logger.error("Price chart: OHLCV fetch failed", exc_info=True)  # noqa: G201
            return [], "Market data unavailable"
        candles = []
        for row in raw or []:
            try:
                candles.append({
                    "t": int(row[0]),
                    "o": float(row[1]),
                    "h": float(row[2]),
                    "l": float(row[3]),
                    "c": float(row[4]),
                    "v": float(row[5]) if len(row) > 5 and row[5] is not None else 0.0,
                })
            except (TypeError, ValueError, IndexError):
                continue
        return candles[-count:], ""

    async def _price_trades(self, since_ms: int | None) -> list[dict[str, Any]]:

        if self.persistence is None:
            return []
        try:
            trades = await asyncio.to_thread(self.persistence.load_trade_history)
            pairs = await asyncio.to_thread(self._pair_trades, trades)
        except Exception:
            self.logger.error("Price chart: trade history failed", exc_info=True)  # noqa: G201
            return []
        markers = []
        for pair in pairs:
            entry_ms = self._timestamp_ms(pair["entry_time"])
            if entry_ms is None or (since_ms is not None and entry_ms < since_ms):
                continue
            entry_price = pair["entry_price"]
            if entry_price is None:
                continue
            markers.append({
                "t": entry_ms,
                "side": pair["side"],
                "action": str(pair["entry_action"]).upper(),
                "price": float(entry_price),
                "kind": "entry",
            })
            exit_ms = self._timestamp_ms(pair["exit_time"])
            if exit_ms is None or pair["exit_price"] is None:
                continue
            markers.append({
                "t": exit_ms,
                "side": pair["side"],
                "action": str(pair["exit_action"]).upper(),
                "price": float(pair["exit_price"]),
                "pnl_pct": pair["pnl_pct"],
                "close_reason": pair["close_reason"],
                "kind": "exit",
            })
        return markers

    async def get_price_chart(self, timeframe: str | None = None) -> dict[str, Any]:
        frame = self._chart_timeframe(timeframe)
        cache_key = f"{PRICE_CHART_CACHE_PREFIX}{frame}"
        ttl_seconds = self.config.TIMEFRAME_MINUTES * 60
        cached = self.dashboard_state.get_cached(cache_key, ttl_seconds=ttl_seconds)
        if cached is not None and cached.get("available"):
            return cached
        if cached is not None and self.dashboard_state.get_cached(
            cache_key, ttl_seconds=PRICE_CHART_ERROR_TTL_SECONDS
        ) is not None:
            return cached
        task = self._price_chart_tasks.get(cache_key)
        if task is None or task.done():
            task = asyncio.create_task(self._load_price_chart(cache_key))
            self._price_chart_tasks[cache_key] = task
        return await asyncio.shield(task)

    async def _load_price_chart(self, cache_key: str) -> dict[str, Any]:
        frame = cache_key.removeprefix(PRICE_CHART_CACHE_PREFIX)
        symbol = self.config.CRYPTO_PAIR
        try:
            candles, reason = await self._load_candles(symbol, frame)
            since_ms = int(candles[0]["t"]) if candles else None
            trades = await self._price_trades(since_ms)
            result = {
                "pair": symbol,
                "timeframe": frame,
                "timeframes": list(PRICE_CHART_DAYS),
                "days": PRICE_CHART_DAYS[frame],
                "available": bool(candles),
                "reason": reason,
                "candles": candles,
                "trades": trades,
            }
            self.dashboard_state.set_cached(cache_key, result)
            return result
        except Exception:
            self.logger.exception("Price chart load failed")
            result = {
                "pair": symbol,
                "timeframe": frame,
                "timeframes": list(PRICE_CHART_DAYS),
                "days": PRICE_CHART_DAYS[frame],
                "available": False,
                "reason": "Market data unavailable",
                "candles": [],
                "trades": [],
            }
            self.dashboard_state.set_cached(cache_key, result)
            return result
