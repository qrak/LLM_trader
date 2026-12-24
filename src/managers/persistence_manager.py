

from __future__ import annotations

import asyncio
import json
import os
import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from src.logger.logger import Logger
from src.managers.sqlite_trade_history import SQLiteTradeHistory
from src.trading.data_models import (
    ENTRY_SIGNALS,
    LONG_ENTRY_SIGNALS,
    SHORT_ENTRY_SIGNALS,
    MarketConditions,
    Position,
    TradeDecision,
    market_verification_is_verified,
)
from src.trading.statistics_calculator import TradingStatistics
from src.utils.data_utils import atomic_write_json, serialize_for_json

HISTORY_EXPORT_LIMIT = 2000


class PersistenceManager:
    ENTRY_DECISION_MATCH_TOLERANCE_SECONDS = 0.5
    EARLIER_RESPONSES_LIMIT = 5

    @staticmethod
    def _ensure_utc(dt: datetime) -> datetime:

        if dt.tzinfo is None:
            return dt.replace(tzinfo=UTC)
        return dt

    def __init__(self, logger: Logger, data_dir: str = "trading_data"):

        self.logger = logger
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)

        self.positions_file = self.data_dir / "positions.json"
        self.previous_response_file = self.data_dir / "previous_response.json"
        self.system_prompt_file = self.data_dir / "system_prompt.json"
        self.last_analysis_file = self.data_dir / "last_analysis.json"
        self.statistics_file = self.data_dir / "statistics.json"
        self.position_monitor_file = self.data_dir / "position_monitor.json"
        self.pending_exit_report_file = self.data_dir / "pending_exit_report.json"

        self._position_cache: Position | None = None
        self._position_cache_valid: bool = False
        self._last_analysis_time_cache: datetime | None = None
        self._last_analysis_time_cache_valid: bool = False

        sqlite_db_path = self.data_dir / "trade_history.db"
        self._sqlite = SQLiteTradeHistory(
            logger=self.logger,
            db_path=str(sqlite_db_path),
        )

    @property
    def sqlite_history(self) -> SQLiteTradeHistory:

        return self._sqlite

    def save_position(self, position: Position | None, *, strict: bool = True) -> None:

        try:
            if position is None:
                try:
                    self.positions_file.unlink(missing_ok=True)
                except PermissionError:
                    atomic_write_json(self.positions_file, None, fsync=True)
                self._position_cache = None
                self._position_cache_valid = True
                return

            data = {
                "entry_price": position.entry_price,
                "stop_loss": position.stop_loss,
                "take_profit": position.take_profit,
                "size": position.size,
                "entry_time": position.entry_time.isoformat(),
                "confidence": position.confidence,
                "direction": position.direction,
                "symbol": position.symbol,
                "confluence_factors": [[name, score] for name, score in position.confluence_factors],
                "entry_fee": position.entry_fee,
                "entry_execution_quality": position.entry_execution_quality,
                "size_pct": position.size_pct,
                "quote_amount": position.quote_amount,
                "atr_at_entry": position.atr_at_entry,
                "atr_percentage_at_entry": position.atr_percentage_at_entry,
                "conditions_at_entry": position.conditions_at_entry.to_dict(),
                "volatility_level": position.volatility_level,
                "sl_distance_pct": position.sl_distance_pct,
                "tp_distance_pct": position.tp_distance_pct,
                "rr_ratio_at_entry": position.rr_ratio_at_entry,
                "adx_at_entry": position.adx_at_entry,
                "rsi_at_entry": position.rsi_at_entry,
                "trend_direction_at_entry": position.trend_direction_at_entry,
                "macd_signal_at_entry": position.macd_signal_at_entry,
                "bb_position_at_entry": position.bb_position_at_entry,
                "volume_state_at_entry": position.volume_state_at_entry,
                "market_sentiment_at_entry": position.market_sentiment_at_entry,
                "order_book_bias_at_entry": position.order_book_bias_at_entry,
                "stop_loss_type_at_entry": position.stop_loss_type_at_entry,
                "stop_loss_check_interval_at_entry": position.stop_loss_check_interval_at_entry,
                "take_profit_type_at_entry": position.take_profit_type_at_entry,
                "take_profit_check_interval_at_entry": position.take_profit_check_interval_at_entry,
                "max_drawdown_pct": position.max_drawdown_pct,
                "max_profit_pct": position.max_profit_pct,
                "max_profit_at": position.max_profit_at.isoformat() if position.max_profit_at else None,
                "regime_profile": position.regime_profile,
                "paper": position.paper,
                "policy_version": position.policy_version,
                "entry_source": position.entry_source,
                "sl_source": position.sl_source,
                "tp_source": position.tp_source,
                "exit_source": position.exit_source,
                "exit_reason": position.exit_reason,
                "model_stop_loss": position.model_stop_loss,
                "model_take_profit": position.model_take_profit,
                "initial_stop_loss": position.initial_stop_loss,
                "initial_take_profit": position.initial_take_profit,
                "tp_cap": position.tp_cap,
                "profit_lock_events": position.profit_lock_events,
                "shadow_rule_id": position.shadow_rule_id,
            }

            data = serialize_for_json(data)

            atomic_write_json(self.positions_file, data, fsync=True)

            self._position_cache = position
            self._position_cache_valid = True

            self.logger.debug("Saved position: %s %s", position.direction, position.symbol)
        except Exception as e:
            self.logger.error("Error saving position: %s", e)
            if strict:
                raise

    async def async_save_position(self, position: Position | None, *, strict: bool = True) -> None:

        await asyncio.to_thread(self.save_position, position, strict=strict)

    def load_position(self, *, strict: bool = False) -> Position | None:

        if self._position_cache_valid:
            return self._position_cache

        if not self.positions_file.exists():
            self._position_cache = None
            self._position_cache_valid = True
            return None

        try:
            with open(self.positions_file, encoding="utf-8") as f:
                data = json.load(f)
                if data is None:
                    self._position_cache = None
                    self._position_cache_valid = True
                    return None
                cf_list = data.get("confluence_factors", [])
                cf_tuple = tuple((name, score) for name, score in cf_list)
                position = Position(
                    entry_price=data["entry_price"],
                    stop_loss=data["stop_loss"],
                    take_profit=data["take_profit"],
                    size=data["size"],
                    entry_time=self._ensure_utc(datetime.fromisoformat(data["entry_time"])),
                    confidence=data.get("confidence", "MEDIUM"),
                    direction=data.get("direction", "LONG"),
                    symbol=data.get("symbol", "BTC/USDC"),
                    confluence_factors=cf_tuple,
                    entry_fee=data.get("entry_fee"),
                    entry_execution_quality=data.get("entry_execution_quality"),
                    quote_amount=data.get("quote_amount", 0.0),
                    size_pct=data.get("size_pct", 0.0),
                    atr_at_entry=data.get("atr_at_entry", 0.0),
                    atr_percentage_at_entry=data.get("atr_percentage_at_entry", 0.0),
                    conditions_at_entry=MarketConditions.from_dict(data["conditions_at_entry"]),
                    volatility_level=data.get("volatility_level", "MEDIUM"),
                    sl_distance_pct=data.get("sl_distance_pct", 0.0),
                    tp_distance_pct=data.get("tp_distance_pct", 0.0),
                    rr_ratio_at_entry=data.get("rr_ratio_at_entry", 0.0),
                    adx_at_entry=data.get("adx_at_entry", 0.0),
                    rsi_at_entry=data.get("rsi_at_entry", 50.0),
                    trend_direction_at_entry=data.get("trend_direction_at_entry", "NEUTRAL"),
                    macd_signal_at_entry=data.get("macd_signal_at_entry", "NEUTRAL"),
                    bb_position_at_entry=data.get("bb_position_at_entry", "MIDDLE"),
                    volume_state_at_entry=data.get("volume_state_at_entry", "NORMAL"),
                    market_sentiment_at_entry=data.get("market_sentiment_at_entry", "NEUTRAL"),
                    order_book_bias_at_entry=data.get("order_book_bias_at_entry", "BALANCED"),
                    stop_loss_type_at_entry=data.get("stop_loss_type_at_entry", "unknown"),
                    stop_loss_check_interval_at_entry=data.get("stop_loss_check_interval_at_entry", "unknown"),
                    take_profit_type_at_entry=data.get("take_profit_type_at_entry", "unknown"),
                    take_profit_check_interval_at_entry=data.get("take_profit_check_interval_at_entry", "unknown"),
                    max_drawdown_pct=data.get("max_drawdown_pct", 0.0),
                    max_profit_pct=data.get("max_profit_pct", 0.0),
                    max_profit_at=(
                        self._ensure_utc(datetime.fromisoformat(data["max_profit_at"]))
                        if data.get("max_profit_at") else None
                    ),
                    regime_profile=data.get("regime_profile", "NEUTRAL"),
                    paper=data.get("paper") is True,
                    policy_version=data.get("policy_version", "unknown"),
                    entry_source=data.get("entry_source", "unknown"),
                    sl_source=data.get("sl_source", "unknown"),
                    tp_source=data.get("tp_source", "unknown"),
                    exit_source=data.get("exit_source", "unknown"),
                    exit_reason=data.get("exit_reason"),
                    model_stop_loss=data.get("model_stop_loss"),
                    model_take_profit=data.get("model_take_profit"),
                    initial_stop_loss=data.get("initial_stop_loss"),
                    initial_take_profit=data.get("initial_take_profit"),
                    tp_cap=data.get("tp_cap") if isinstance(data.get("tp_cap"), dict) else None,
                    profit_lock_events=(
                        [event for event in data["profit_lock_events"] if isinstance(event, dict)]
                        if isinstance(data.get("profit_lock_events"), list)
                        else []
                    ),
                    shadow_rule_id=data.get("shadow_rule_id"),
                )

                self._position_cache = position
                self._position_cache_valid = True

                return position
        except Exception as e:
            self.logger.error("Error loading position: %s", e)
            if strict:
                raise
            return None

    def validate_loaded_position(self, expected_symbol: str | None = None) -> list[str]:

        warnings: list[str] = []
        if not self.positions_file.exists():
            return warnings

        try:
            raw = json.loads(self.positions_file.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as e:
            warnings.append(
                f"positions.json exists but could not be parsed: {e}. "
                "The file may be corrupt — consider removing it."
            )
            return warnings

        position = self._position_cache if self._position_cache_valid else None
        if position is None:
            if raw is not None:
                warnings.append(
                    "positions.json exists but could not be loaded. "
                    "The file may be corrupt — review or remove it before trading."
                )
            return warnings

        if expected_symbol and position.symbol != expected_symbol:
            warnings.append(
                f"CONFIG MISMATCH: Existing position is for {position.symbol}, "
                f"but the current config targets {expected_symbol}. "
                "The loaded position will be used, but SL/TP levels may be "
                "invalid for the current trading pair. Review before trading."
            )

        unknown_keys = [k for k in raw if k not in {
            "entry_price", "stop_loss", "take_profit", "size", "entry_time",
            "confidence", "direction", "symbol", "confluence_factors",
            "entry_fee", "quote_amount", "size_pct", "atr_at_entry",
            "atr_percentage_at_entry", "conditions_at_entry",
            "volatility_level", "sl_distance_pct", "tp_distance_pct",
            "rr_ratio_at_entry", "adx_at_entry", "rsi_at_entry",
            "trend_direction_at_entry", "macd_signal_at_entry",
            "bb_position_at_entry", "volume_state_at_entry",
            "market_sentiment_at_entry", "order_book_bias_at_entry",
            "stop_loss_type_at_entry", "stop_loss_check_interval_at_entry",
            "take_profit_type_at_entry", "take_profit_check_interval_at_entry",
            "max_drawdown_pct", "max_profit_pct", "max_profit_at", "entry_execution_quality", "regime_profile", "paper",
            "policy_version", "entry_source", "sl_source", "tp_source", "exit_source",
            "exit_reason", "model_stop_loss", "model_take_profit", "initial_stop_loss",
            "initial_take_profit", "tp_cap", "profit_lock_events", "shadow_rule_id",
        }]
        if unknown_keys:
            warnings.append(
                f"positions.json contains unrecognized fields: {', '.join(sorted(unknown_keys))}. "
                "This may indicate a version mismatch or corrupted state."
            )

        return warnings

    def save_trade_decision(self, decision: TradeDecision) -> int:

        decision_dict = decision.to_dict()
        sanitized = serialize_for_json(decision_dict)
        if isinstance(sanitized.get("indicators_json"), (dict, list)):
            sanitized["indicators_json"] = json.dumps(sanitized["indicators_json"])

        try:
            row_id = self._sqlite.insert(sanitized)
            if row_id:
                self.logger.debug("Saved trade decision to SQLite (row %d): %s @ $%s",
                                  row_id, decision.action, f"{decision.price:,.2f}")
                return row_id
        except Exception as e:  # noqa: BLE001
            self.logger.error("SQLite save failed: %s", e)
        raise RuntimeError("Failed to save trade decision to SQLite")

    async def async_save_trade_decision(self, decision: TradeDecision) -> int:

        return await asyncio.to_thread(self.save_trade_decision, decision)

    def apply_entry_fill(
        self, position: Position, *, row_id: int | None = None, history_time: str | None = None,
    ) -> int:

        history_id = self._sqlite.update_entry_fill(
            entry_time=datetime.fromisoformat(history_time) if history_time else position.entry_time,
            symbol=position.symbol,
            actions=LONG_ENTRY_SIGNALS if position.direction == "LONG" else SHORT_ENTRY_SIGNALS,
            price=position.entry_price, quantity=position.size, fee=position.entry_fee,
            tolerance_seconds=0.0 if history_time else self.ENTRY_DECISION_MATCH_TOLERANCE_SECONDS,
            row_id=row_id,
            execution_quality={"eligible": market_verification_is_verified(position.entry_execution_quality),
                               "entry": position.entry_execution_quality},
        )
        self.save_position(position, strict=True)
        return history_id

    def load_trade_history(self, limit: int | None = HISTORY_EXPORT_LIMIT) -> list[dict[str, Any]]:

        return self._sqlite.export_json(limit=limit)

    def get_entry_decision_for_position(
        self,
        entry_time: datetime,
        symbol: str | None = None,
    ) -> TradeDecision | None:

        try:
            entry_time_utc = self._ensure_utc(entry_time)
            since = (entry_time_utc - timedelta(seconds=self.ENTRY_DECISION_MATCH_TOLERANCE_SECONDS)).isoformat()
            until = (entry_time_utc + timedelta(seconds=self.ENTRY_DECISION_MATCH_TOLERANCE_SECONDS)).isoformat()

            candidates = self._sqlite.query(
                symbol=symbol,
                limit=10,
                since=since,
                until=until,
            )
            entry_actions = ENTRY_SIGNALS
            best_match: tuple[float, dict[str, Any], datetime] | None = None

            for decision_dict in candidates:
                action = decision_dict.get("action", "")
                timestamp_str = decision_dict.get("timestamp", "")

                if action not in entry_actions or not timestamp_str:
                    continue

                try:
                    decision_time = self._ensure_utc(datetime.fromisoformat(timestamp_str))
                except (TypeError, ValueError):
                    continue

                time_diff = abs((decision_time - entry_time_utc).total_seconds())
                if time_diff > self.ENTRY_DECISION_MATCH_TOLERANCE_SECONDS:
                    continue
                if best_match is None or time_diff < best_match[0]:
                    best_match = (time_diff, decision_dict, decision_time)

            if best_match:
                _, decision_dict, decision_time = best_match
                action = decision_dict.get("action", "")
                return TradeDecision(
                    timestamp=decision_time,
                    symbol=decision_dict.get("symbol", "BTC/USDC"),
                    action=action,
                    confidence=decision_dict.get("confidence", "MEDIUM"),
                    price=decision_dict.get("price", 0.0),
                    stop_loss=decision_dict.get("stop_loss"),
                    take_profit=decision_dict.get("take_profit"),
                    position_size=decision_dict.get("position_size", 0.0),
                    quote_amount=decision_dict.get("quote_amount", 0.0),
                    quantity=decision_dict.get("quantity", 0.0),
                    fee=decision_dict.get("fee"),
                    reasoning=decision_dict.get("reasoning", ""),
                    execution_quality=decision_dict.get("execution_quality"),
                )

            self.logger.warning("Could not find entry decision for position at %s", entry_time)
            return None

        except Exception as e:  # noqa: BLE001
            self.logger.error("Error retrieving entry decision from SQLite: %s", e)
            return None

    def get_stop_updates_for_position(
        self,
        entry_time: datetime,
        close_time: datetime,
        symbol: str | None = None,
    ) -> list[dict[str, Any]]:

        try:
            rows = self._sqlite.query(
                symbol=symbol,
                action="UPDATE",
                limit=20,
                since=self._ensure_utc(entry_time).isoformat(),
                until=self._ensure_utc(close_time).isoformat(),
                order="ASC",
            )
        except Exception as e:  # noqa: BLE001
            self.logger.error("Error retrieving stop updates from SQLite: %s", e)
            return []
        return [
            {
                "timestamp": row.get("timestamp", ""),
                "stop_loss": row.get("stop_loss"),
                "reasoning": row.get("reasoning") or "",
            }
            for row in rows
        ]

    def save_statistics(self, stats: TradingStatistics) -> None:

        try:
            data = serialize_for_json(stats.to_dict())
            atomic_write_json(self.statistics_file, data)
            self.logger.debug("Saved statistics: %s trades", stats.total_trades)
        except Exception as e:  # noqa: BLE001
            self.logger.error("Error saving statistics: %s", e)

    def load_statistics(self) -> TradingStatistics:

        if not self.statistics_file.exists():
            return TradingStatistics()
        try:
            with open(self.statistics_file, encoding="utf-8") as f:
                data = json.load(f)
                return TradingStatistics.from_dict(data)
        except Exception as e:  # noqa: BLE001
            self.logger.error("Error loading statistics: %s", e)
            return TradingStatistics()

    def save_position_monitor_state(self, state: dict[str, Any]) -> None:

        try:
            data = serialize_for_json(state)
            atomic_write_json(self.position_monitor_file, data)
        except Exception as e:  # noqa: BLE001
            self.logger.error("Error saving position monitor state: %s", e)

    async def async_save_position_monitor_state(self, state: dict[str, Any]) -> None:

        await asyncio.to_thread(self.save_position_monitor_state, state)

    def load_position_monitor_state(self) -> dict[str, Any]:

        if not self.position_monitor_file.exists():
            return {}
        try:
            with open(self.position_monitor_file, encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:  # noqa: BLE001
            self.logger.error("Error loading position monitor state: %s", e)
            return {}

    async def async_load_position_monitor_state(self) -> dict[str, Any]:

        return await asyncio.to_thread(self.load_position_monitor_state)

    def clear_position_monitor_state(self) -> None:

        try:
            if self.position_monitor_file.exists():
                self.position_monitor_file.unlink()
        except Exception as e:  # noqa: BLE001
            self.logger.error("Error clearing position monitor state: %s", e)

    async def async_clear_position_monitor_state(self) -> None:

        await asyncio.to_thread(self.clear_position_monitor_state)

    def save_pending_exit_report(self, reason: str) -> None:

        try:
            atomic_write_json(self.pending_exit_report_file, {"reason": reason}, fsync=True)
        except Exception as e:  # noqa: BLE001
            self.logger.error("Error saving pending exit report: %s", e)

    def load_pending_exit_report(self) -> str | None:

        if not self.pending_exit_report_file.exists():
            return None
        try:
            with open(self.pending_exit_report_file, encoding="utf-8") as f:
                reason = json.load(f).get("reason")
            return reason if isinstance(reason, str) and reason else None
        except Exception as e:  # noqa: BLE001
            self.logger.error("Error loading pending exit report: %s", e)
            return None

    def clear_pending_exit_report(self) -> None:

        try:
            if self.pending_exit_report_file.exists():
                self.pending_exit_report_file.unlink()
        except Exception as e:  # noqa: BLE001
            self.logger.error("Error clearing pending exit report: %s", e)

    def save_previous_response(
        self,
        response: str,
        technical_data: dict[str, Any] | None = None,
        prompt: str | None = None,
        symbol: str | None = None,
        timeframe: str | None = None,
        cycle_facts: dict[str, Any] | None = None,
    ) -> None:

        try:
            response_dict = {"text_analysis": response}

            if technical_data:
                serialized_data = serialize_for_json(technical_data)
                response_dict.update(serialized_data)

            data_to_save = {
                "response": response_dict,
                "timestamp": datetime.now(UTC).isoformat(),
                "symbol": symbol,
                "timeframe": timeframe,
                "earlier_responses": self._earlier_responses_after_save(),
            }

            if prompt:
                data_to_save["prompt"] = prompt
            if cycle_facts:
                data_to_save["cycle_facts"] = cycle_facts

            data_to_save = serialize_for_json(data_to_save)

            atomic_write_json(self.previous_response_file, data_to_save)

            self.logger.debug("Saved previous response with %s indicators", len(technical_data) if technical_data else 0)
        except Exception as e:  # noqa: BLE001
            self.logger.error("Error saving previous response: %s", e)

    def _earlier_responses_after_save(self) -> list[dict[str, Any]]:

        current = self.load_previous_response()
        if not current or not current.get("response"):
            return []
        earlier = current.get("earlier_responses") or []
        earlier.append({
            "timestamp": current.get("timestamp"),
            "symbol": current.get("symbol"),
            "timeframe": current.get("timeframe"),
            "response": current["response"],
        })
        return earlier[-self.EARLIER_RESPONSES_LIMIT:]

    async def async_save_previous_response(
        self,
        response: str,
        technical_data: dict[str, Any] | None = None,
        prompt: str | None = None,
        symbol: str | None = None,
        timeframe: str | None = None,
        cycle_facts: dict[str, Any] | None = None,
    ) -> None:

        await asyncio.to_thread(
            self.save_previous_response,
            response,
            technical_data,
            prompt,
            symbol,
            timeframe,
            cycle_facts,
        )

    def save_system_prompt(self, system_prompt: str) -> None:

        try:
            atomic_write_json(
                self.system_prompt_file,
                {
                    "system_prompt": system_prompt,
                    "timestamp": datetime.now(UTC).isoformat(),
                },
            )
        except Exception as e:  # noqa: BLE001
            self.logger.error("Error saving system prompt: %s", e)

    def save_latest_decision(self, decision_data: dict[str, Any]) -> None:

        decision_path = self.data_dir / "latest_decision.json"
        decision_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            fd, tmp_path = tempfile.mkstemp(
                dir=str(decision_path.parent), suffix=".json"
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(decision_data, f, indent=2)
                os.replace(tmp_path, str(decision_path))
            except Exception:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
                raise
            self.logger.debug("Saved latest decision: signal=%s", decision_data.get("signal"))
        except Exception as e:
            self.logger.error("Error saving latest decision: %s", e, exc_info=True)  # noqa: G201
            raise

    def clear_latest_decision(self) -> None:

        try:
            decision_path = self.data_dir / "latest_decision.json"
            if decision_path.exists():
                decision_path.unlink()
                self.logger.debug("Cleared stale latest_decision.json fallback")
        except OSError as e:
            self.logger.warning("Failed to clear latest_decision.json: %s", e)

    async def async_load_previous_response(self) -> dict[str, Any] | None:

        return await asyncio.to_thread(self.load_previous_response)

    def load_previous_response(self) -> dict[str, Any] | None:

        if not self.previous_response_file.exists():
            return None

        try:
            with open(self.previous_response_file, encoding="utf-8") as f:
                data = json.load(f)

                response_data = data.get("response", {})
                text_analysis = response_data.get("text_analysis", "")
                technical_indicators = {k: v for k, v in response_data.items() if k != "text_analysis"}

                earlier = data.get("earlier_responses")
                return {
                    "response": text_analysis,
                    "technical_indicators": technical_indicators if technical_indicators else None,
                    "timestamp": data.get("timestamp"),
                    "symbol": data.get("symbol"),
                    "timeframe": data.get("timeframe"),
                    "cycle_facts": data.get("cycle_facts") if isinstance(data.get("cycle_facts"), dict) else None,
                    "earlier_responses": [
                        entry for entry in earlier
                        if isinstance(entry, dict) and isinstance(entry.get("response"), str)
                    ] if isinstance(earlier, list) else [],
                }
        except Exception as e:  # noqa: BLE001
            self.logger.error("Error loading previous response: %s", e)
            return None

    @staticmethod
    def scope_previous_response(
        data: dict[str, Any] | None, symbol: str | None, timeframe: str | None
    ) -> dict[str, Any] | None:

        if not data or not symbol or not timeframe:
            return data
        if data.get("symbol") not in (None, symbol):
            return None
        if data.get("timeframe") not in (None, timeframe):
            return None
        scoped = dict(data)
        scoped["earlier_responses"] = [
            entry
            for entry in data.get("earlier_responses") or []
            if entry.get("symbol") == symbol and entry.get("timeframe") == timeframe
        ]
        return scoped

    def save_last_analysis_time(self, timestamp: datetime | None = None) -> None:

        try:
            if timestamp is None:
                timestamp = datetime.now(UTC)

            self._last_analysis_time_cache = timestamp
            self._last_analysis_time_cache_valid = True

            atomic_write_json(self.last_analysis_file, {"timestamp": timestamp.isoformat()})

        except Exception as e:  # noqa: BLE001
            self.logger.error("Error saving last analysis time: %s", e)

    async def async_save_last_analysis_time(self, timestamp: datetime | None = None) -> None:

        await asyncio.to_thread(self.save_last_analysis_time, timestamp)

    def get_last_analysis_time(self) -> datetime | None:

        if self._last_analysis_time_cache_valid:
            return self._last_analysis_time_cache

        if not self.last_analysis_file.exists():
            self._last_analysis_time_cache = None
            self._last_analysis_time_cache_valid = True
            return None

        try:
            with open(self.last_analysis_file, encoding="utf-8") as f:
                data = json.load(f)
                dt = self._ensure_utc(datetime.fromisoformat(data["timestamp"]))
                self._last_analysis_time_cache = dt
                self._last_analysis_time_cache_valid = True
                return dt
        except Exception as e:  # noqa: BLE001
            self.logger.warning("Could not get last analysis time: %s", e)
            return None
