from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from .guards import GuardResult


class PortfolioRiskPolicy:
    def check(
        self,
        intent: Any,
        risk: Any,
        account: Any,
        config: Any,
        now: datetime | None = None,
    ) -> GuardResult:
        checked_at = now or datetime.now(timezone.utc)
        if account is None:
            return self._block(
                "portfolio_unavailable", "Shared account is not available", checked_at,
            )
        try:
            capital = float(account.get_current_capital())
            positions = account.open_positions()
            daily_pnl = float(account.daily_realized_pnl(checked_at))
            streak = int(account.consecutive_losses())
            latest_loss_time = account.latest_closed_trade_time()
            max_daily_loss = float(config.MAX_DAILY_LOSS_PCT)
            max_exposure = float(config.MAX_PORTFOLIO_EXPOSURE_PCT)
            max_open = int(config.MAX_OPEN_POSITIONS)
            max_same_direction = int(config.MAX_SAME_DIRECTION_POSITIONS)
            loss_streak_limit = int(config.LOSS_STREAK_LIMIT)
            cooldown_hours = float(config.LOSS_STREAK_COOLDOWN_HOURS)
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

        if (
            loss_streak_limit > 0
            and cooldown_hours > 0
            and streak >= loss_streak_limit
            and latest_loss_time is not None
        ):
            elapsed_hours = (checked_at - latest_loss_time).total_seconds() / 3600.0
            if elapsed_hours < cooldown_hours:
                return self._block(
                    "portfolio_loss_streak",
                    f"{streak} consecutive losses; cooldown {cooldown_hours:g}h not elapsed",
                    checked_at,
                    {"loss_streak": streak, "limit": loss_streak_limit},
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
