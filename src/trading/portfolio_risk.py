from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from .guards import GuardResult


@dataclass(frozen=True, slots=True)
class LossStreakState:
    available: bool
    active: bool
    streak: int
    limit: int
    cooldown_hours: float
    latest_closed_at: datetime | None
    cooldown_expires_at: datetime | None
    checked_at: datetime
    reason: str


class PortfolioRiskPolicy:
    def check(
        self,
        intent: Any,
        risk: Any,
        account: Any,
        config: Any,
        now: datetime | None = None,
    ) -> GuardResult:
        checked_at = now or datetime.now(UTC)
        if account is None:
            return self._block(
                "portfolio_unavailable", "Shared account is not available", checked_at,
            )
        try:
            capital = float(account.get_current_capital())
            positions = account.open_positions()
            daily_pnl = float(account.daily_realized_pnl(checked_at))
            max_daily_loss = float(config.MAX_DAILY_LOSS_PCT)
            max_exposure = float(config.MAX_PORTFOLIO_EXPOSURE_PCT)
            max_open = int(config.MAX_OPEN_POSITIONS)
            max_same_direction = int(config.MAX_SAME_DIRECTION_POSITIONS)
        except Exception:  # noqa: BLE001
            return self._block(
                "portfolio_unavailable", "Shared account state could not be read", checked_at,
            )

        if max_daily_loss > 0 and capital > 0 and daily_pnl < 0:
            loss_fraction = -daily_pnl / capital
            if loss_fraction >= max_daily_loss:
                return self._block(
                    "portfolio_daily_loss",
                    f"Daily realized loss {loss_fraction:.2%} reached limit {max_daily_loss:.2%}",
                    checked_at,
                    {"daily_pnl_quote": daily_pnl, "limit": max_daily_loss},
                )

        loss_streak = self.loss_streak_state(account, config, checked_at)
        if not loss_streak.available:
            return self._block("portfolio_unavailable", loss_streak.reason, checked_at)
        if loss_streak.active:
            return self._block(
                "portfolio_loss_streak",
                loss_streak.reason,
                checked_at,
                {"loss_streak": loss_streak.streak, "limit": loss_streak.limit},
            )

        if max_open > 0 and len(positions) >= max_open:
            return self._block(
                "portfolio_open_positions",
                f"Open positions {len(positions)} reached limit {max_open}",
                checked_at,
                {"open_positions": len(positions), "limit": max_open},
            )

        direction = str(getattr(intent, "direction", "")).upper()
        same_direction = sum(
            1 for position in positions
            if str(position.get("side") or "").upper() == direction
        )
        if max_same_direction > 0 and same_direction >= max_same_direction:
            return self._block(
                "portfolio_same_direction",
                f"Open {direction} positions {same_direction} reached limit {max_same_direction}",
                checked_at,
                {"same_direction": same_direction, "limit": max_same_direction},
            )

        exposure = sum(float(position.get("quote_amount") or 0.0) for position in positions)
        planned = float(getattr(risk, "quote_amount", 0.0) or 0.0)
        if max_exposure > 0 and capital > 0:
            exposure_fraction = (exposure + planned) / capital
            if exposure_fraction > max_exposure:
                return self._block(
                    "portfolio_exposure",
                    f"Projected exposure {exposure_fraction:.2%} exceeds limit {max_exposure:.2%}",
                    checked_at,
                    {"exposure_quote": exposure + planned, "limit": max_exposure},
                )

        return GuardResult(guard_name="portfolio_risk", passed=True, checked_at=checked_at)

    def loss_streak_state(
        self,
        account: Any,
        config: Any,
        now: datetime | None = None,
    ) -> LossStreakState:
        checked_at = self._as_utc(now or datetime.now(UTC))
        if account is None:
            return LossStreakState(
                False, False, 0, 0, 0.0, None, None, checked_at,
                "Shared account is not available",
            )
        try:
            streak = int(account.consecutive_losses())
            latest_closed = account.latest_closed_trade_time()
            limit = int(config.LOSS_STREAK_LIMIT)
            cooldown = float(config.LOSS_STREAK_COOLDOWN_HOURS)
        except Exception:  # noqa: BLE001
            return LossStreakState(
                False, False, 0, 0, 0.0, None, None, checked_at,
                "Shared account state could not be read",
            )
        latest = self._as_utc(latest_closed) if latest_closed is not None else None
        if limit <= 0 or cooldown <= 0:
            return LossStreakState(
                True, False, max(streak, 0), max(limit, 0), max(cooldown, 0.0), latest,
                None, checked_at, "Loss-streak guard is disabled by config",
            )
        expires = latest + timedelta(hours=cooldown) if latest is not None else None
        if streak >= limit and latest is not None and expires is not None and checked_at < expires:
            return LossStreakState(
                True, True, streak, limit, cooldown, latest, expires, checked_at,
                f"{streak} consecutive losses; cooldown {cooldown:g}h not elapsed",
            )
        reason = (
            "Cooldown elapsed"
            if expires is not None and streak >= limit and checked_at >= expires
            else "No active loss-streak cooldown"
        )
        return LossStreakState(
            True, False, streak, limit, cooldown, latest, expires, checked_at, reason,
        )

    @staticmethod
    def _as_utc(value: datetime) -> datetime:
        return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)

    @staticmethod
    def _block(
        guard_name: str,
        reason: str,
        checked_at: datetime,
        metadata: dict[str, Any] | None = None,
    ) -> GuardResult:
        return GuardResult(
            guard_name=guard_name,
            passed=False,
            reason=reason,
            metadata=metadata or {},
            checked_at=checked_at,
        )
