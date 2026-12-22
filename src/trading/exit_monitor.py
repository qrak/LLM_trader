

import math
from datetime import UTC, datetime
from typing import Any, TypeGuard

from src.utils.timeframe_validator import TimeframeValidator


class ExitMonitor:
    VALID_EXIT_TYPES = {"soft", "hard"}  # noqa: RUF012
    STOP_LOSS = "stop_loss"
    TAKE_PROFIT = "take_profit"

    def __init__(self, config: Any, timeframe: str, default_status_interval_seconds: int,
                 logger: Any = None) -> None:
        self.config = config
        self.timeframe = timeframe
        self.default_status_interval_seconds = default_status_interval_seconds
        self.logger = logger
        self.stop_loss_confirm_seconds = float(getattr(config, "STOP_LOSS_CONFIRM_SECONDS", 0.0))
        self.take_profit_confirm_seconds = float(getattr(config, "TAKE_PROFIT_CONFIRM_SECONDS", 0.0))
        self._breaches: dict[str, tuple[tuple[str, datetime, float | None], datetime, datetime]] = {}

    @staticmethod
    def valid_price(price: Any) -> TypeGuard[float]:
        return not isinstance(price, bool) and isinstance(price, (int, float)) and math.isfinite(price) and price > 0

    @classmethod
    def ticker_price(cls, ticker: dict[str, Any] | None) -> float | None:
        if not ticker:
            return None
        raw = ticker.get("last")
        if raw is None:
            raw = ticker.get("close")
        if raw is None or isinstance(raw, bool):
            return None
        try:
            price = float(raw)
        except (TypeError, ValueError, OverflowError):
            return None
        return price if cls.valid_price(price) else None

    @classmethod
    def exit_kinds(cls) -> tuple[str, str]:

        return cls.STOP_LOSS, cls.TAKE_PROFIT

    @staticmethod
    def last_check_key(exit_kind: str) -> str:

        return "last_stop_loss_check_at" if exit_kind == ExitMonitor.STOP_LOSS else "last_take_profit_check_at"

    @staticmethod
    def _normalize_exit_type(value: Any, label: str) -> str:
        normalized = str(value).strip().lower()
        if normalized not in ExitMonitor.VALID_EXIT_TYPES:
            raise ValueError(f"Invalid {label} type '{value}'. Expected soft or hard.")
        return normalized

    @staticmethod
    def _parse_monitor_timestamp(value: Any) -> datetime | None:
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
    def seconds_until_due(last_check: datetime | None, interval_seconds: int, now: datetime) -> float:

        if last_check is None:
            return 0.0
        elapsed = (now - last_check).total_seconds()
        return max(0.0, interval_seconds - elapsed)

    def validate(self) -> None:

        for exit_kind in self.exit_kinds():
            self.exit_type(exit_kind)
            self._validate_interval(self.interval(exit_kind), exit_kind)

    def exit_type(self, exit_kind: str) -> str:

        if exit_kind == self.STOP_LOSS:
            return self._normalize_exit_type(self.config.STOP_LOSS_TYPE, "stop loss")
        return self._normalize_exit_type(self.config.TAKE_PROFIT_TYPE, "take profit")

    def interval(self, exit_kind: str) -> str:

        if exit_kind == self.STOP_LOSS:
            return str(self.config.STOP_LOSS_CHECK_INTERVAL).strip().lower()
        return str(self.config.TAKE_PROFIT_CHECK_INTERVAL).strip().lower()

    def interval_seconds(self, exit_kind: str) -> int:

        if exit_kind == self.STOP_LOSS:
            return self.config.STOP_LOSS_CHECK_INTERVAL_SECONDS
        return self.config.TAKE_PROFIT_CHECK_INTERVAL_SECONDS

    def status_interval_seconds(self) -> int:

        hard_intervals = [
            self.interval_seconds(exit_kind)
            for exit_kind in self.exit_kinds()
            if self.exit_type(exit_kind) == "hard"
        ]
        return min(hard_intervals) if hard_intervals else self.default_status_interval_seconds

    def is_due(self, exit_kind: str, now: datetime, state: dict[str, Any]) -> bool:

        if self.exit_type(exit_kind) != "hard":
            return False
        last_check = self._parse_monitor_timestamp(state.get(self.last_check_key(exit_kind)))
        return self.seconds_until_due(last_check, self.interval_seconds(exit_kind), now) <= 0

    def due_hard_exits(self, now: datetime, state: dict[str, Any]) -> list[str]:

        return [exit_kind for exit_kind in self.exit_kinds() if self.is_due(exit_kind, now, state)]

    def is_status_due(self, now: datetime, state: dict[str, Any]) -> bool:

        last_status_sent_at = self._parse_monitor_timestamp(state.get("last_status_sent_at"))
        return self.seconds_until_due(last_status_sent_at, self.status_interval_seconds(), now) <= 0

    async def check_soft_exits(self, strategy: Any, current_price: float, close_lock: Any) -> str | None:

        async with close_lock:
            if not strategy.current_position:
                return None

            stop_loss_type = self.exit_type(self.STOP_LOSS)
            take_profit_type = self.exit_type(self.TAKE_PROFIT)

            if stop_loss_type == "soft" and take_profit_type == "soft":
                return await strategy.check_position(current_price)
            if stop_loss_type == "soft":
                return await strategy.check_stop_loss(current_price)
            if take_profit_type == "soft":
                return await strategy.check_take_profit(current_price)

        return None

    async def check_hard_exits(
        self,
        strategy: Any,
        current_price: float | None,
        now: datetime,
        state: dict[str, Any],
        close_lock: Any,
    ) -> tuple[str | None, dict[str, datetime]]:

        close_reason = None
        due_exits = self.due_hard_exits(now, state)
        async with close_lock:
            position = strategy.current_position
            if not position:
                self._breaches.clear()
                return None, {}

            if not self.valid_price(current_price):
                self._breaches.clear()
                return None, {self.last_check_key(kind): now for kind in due_exits}

            timestamps = {self.last_check_key(kind): now for kind in due_exits}

            ready_exits = [
                exit_kind for exit_kind in due_exits
                if self._breach_confirmed(exit_kind, position, current_price, now)
            ]
            if self.STOP_LOSS in ready_exits and self.TAKE_PROFIT in ready_exits:
                close_reason = await strategy.check_position(current_price)
                return close_reason, timestamps

            for exit_kind in ready_exits:
                if exit_kind == self.STOP_LOSS:
                    close_reason = await strategy.check_stop_loss(current_price)
                else:
                    close_reason = await strategy.check_take_profit(current_price)
                if close_reason or not strategy.current_position:
                    break

        return close_reason, timestamps

    def _breach_confirmed(self, exit_kind: str, position: Any, current_price: float,
                          now: datetime) -> bool:

        if exit_kind == self.STOP_LOSS:
            confirm = self.stop_loss_confirm_seconds
            predicate = position.is_stop_hit if confirm > 0 else None
            level = position.stop_loss if confirm > 0 else None
        else:
            confirm = self.take_profit_confirm_seconds
            predicate = position.is_target_hit if confirm > 0 else None
            level = position.take_profit if confirm > 0 else None
        if predicate is None:
            return True
        previous = self._breaches.pop(exit_kind, None)
        if not predicate(current_price):
            if previous is not None and self.logger is not None:
                self.logger.info("%s breach cleared at %.2f — no exit", exit_kind, current_price)
            return False
        key = (position.symbol, position.entry_time, level)
        since = now
        if previous is not None and previous[0] == key:
            gap = (now - previous[2]).total_seconds()
            if 0 <= gap < 2 * self.interval_seconds(exit_kind):
                since = previous[1]
        if since == now and self.logger is not None:
            self.logger.info(
                "%s breached at %.2f — starting %.0fs of breach observations",
                exit_kind, current_price, confirm,
            )
        self._breaches[exit_kind] = (key, since, now)
        return (now - since).total_seconds() >= confirm

    def seconds_until_next_tick(self, state: dict[str, Any], now: datetime) -> float:

        delays = [
            self.seconds_until_due(
                self._parse_monitor_timestamp(state.get("last_status_sent_at")),
                self.status_interval_seconds(),
                now,
            )
        ]
        for exit_kind in self.exit_kinds():
            if self.exit_type(exit_kind) == "hard":
                delays.append(
                    self.seconds_until_due(
                        self._parse_monitor_timestamp(state.get(self.last_check_key(exit_kind))),
                        self.interval_seconds(exit_kind),
                        now,
                    )
                )
        return min(delays) if delays else self.default_status_interval_seconds

    async def load_state(self, persistence: Any) -> dict[str, Any]:

        return await persistence.async_load_position_monitor_state()

    async def save_state(self, persistence: Any, symbol: str, **timestamps: datetime) -> None:

        state = await self.load_state(persistence)
        state.update({
            "symbol": symbol,
            "stop_loss_type": self.exit_type(self.STOP_LOSS),
            "stop_loss_check_interval": self.interval(self.STOP_LOSS),
            "take_profit_type": self.exit_type(self.TAKE_PROFIT),
            "take_profit_check_interval": self.interval(self.TAKE_PROFIT),
        })
        for key, value in timestamps.items():
            if value is not None:
                state[key] = value.astimezone(UTC).isoformat()
        await persistence.async_save_position_monitor_state(state)

    async def clear_state(self, persistence: Any) -> None:

        self._breaches.clear()
        await persistence.async_clear_position_monitor_state()

    def _validate_interval(self, interval: Any, exit_kind: str) -> int:
        label = "stop loss" if exit_kind == self.STOP_LOSS else "take profit"
        seconds = TimeframeValidator.parse_period_to_seconds(str(interval).strip().lower())
        if seconds <= 0:
            raise ValueError(f"{label} interval must be positive")
        timeframe_seconds = TimeframeValidator.to_minutes(self.timeframe) * 60
        if seconds > timeframe_seconds:
            raise ValueError(f"{label} interval '{interval}' must not be greater than timeframe '{self.timeframe}'")
        return seconds
