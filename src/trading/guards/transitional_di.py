from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any

from src.trading.strategy_profile import (
    normalize_strategy_profile,
    strategy_profile_policy,
)
from src.trading.threshold_defaults import apply_defaults

from . import GuardResult


class TransitionalDiGuard:
    name = "transitional_di"

    def __init__(
        self,
        threshold_provider: Callable[[], Mapping[str, Any] | None] | None = None,
    ) -> None:
        self._threshold_provider = threshold_provider

    def check(self, intent, /, *, capital: float, config) -> GuardResult:  # noqa: ARG002
        paper = bool(getattr(config, "PAPER_MODE", False))
        signal = str(intent.signal).upper()
        profile = normalize_strategy_profile(getattr(config, "STRATEGY_PROFILE", None))
        metadata: dict[str, Any] = {"paper_mode": paper, "signal": signal}

        if not strategy_profile_policy(profile).transitional_di_enabled:
            return GuardResult(
                guard_name=self.name,
                passed=True,
                reason=f"Strategy profile '{profile}' disables the DI filter",
                metadata={**metadata, "strategy_profile": profile},
            )

        if not paper:
            return GuardResult(
                guard_name=self.name,
                passed=True,
                reason="PAPER-only DI filter inactive",
                metadata=metadata,
            )

        if signal not in ("BUY", "SELL"):
            return GuardResult(
                guard_name=self.name,
                passed=True,
                reason=f"Signal '{signal}' is not a BUY/SELL entry",
                metadata=metadata,
            )

        thresholds = self._threshold_provider() if self._threshold_provider is not None else None
        threshold = self._finite(apply_defaults(thresholds)["adx_strong_threshold"])
        conditions = intent.market_conditions
        choppiness = self._printed(getattr(conditions, "choppiness", None))
        adx = self._printed(getattr(conditions, "adx", None))
        plus_di = self._printed(getattr(conditions, "plus_di", None))
        minus_di = self._printed(getattr(conditions, "minus_di", None))
        metadata.update(
            choppiness=choppiness,
            adx=adx,
            plus_di=plus_di,
            minus_di=minus_di,
            adx_strong_threshold=threshold,
        )

        if None in (threshold, choppiness, adx, plus_di, minus_di):
            return GuardResult(
                guard_name=self.name,
                passed=True,
                reason="DI filter inputs unavailable; entry not blocked",
                metadata=metadata,
            )

        assert threshold is not None and choppiness is not None and adx is not None
        assert plus_di is not None and minus_di is not None
        gap = round(abs(plus_di - minus_di), 2)
        dominant = "+DI" if plus_di > minus_di else "-DI" if minus_di > plus_di else None
        against = (signal == "SELL" and dominant == "+DI") or (
            signal == "BUY" and dominant == "-DI"
        )
        metadata.update(di_gap=gap, dominant_di=dominant, against_dominant=against)

        if not 38.20 <= choppiness <= 61.80:
            return GuardResult(
                guard_name=self.name,
                passed=True,
                reason=f"Choppiness {choppiness:.2f} outside TRANSITIONAL range 38.20-61.80",
                metadata=metadata,
            )
        if adx >= threshold:
            return GuardResult(
                guard_name=self.name,
                passed=True,
                reason=f"ADX {adx:.2f} >= threshold {threshold:g}",
                metadata=metadata,
            )
        if gap <= 5.00:
            return GuardResult(
                guard_name=self.name,
                passed=True,
                reason=f"DI gap {gap:.2f} <= 5.00",
                metadata=metadata,
            )
        if not against:
            return GuardResult(
                guard_name=self.name,
                passed=True,
                reason=f"{signal} is with leading {dominant}",
                metadata=metadata,
            )

        return GuardResult(
            guard_name=self.name,
            passed=False,
            reason=(
                f"Paper {signal} is against leading {dominant} (gap {gap:.2f} > 5.00) "
                f"in TRANSITIONAL (choppiness {choppiness:.2f}, ADX {adx:.2f} < {threshold:g})"
            ),
            metadata=metadata,
        )

    @staticmethod
    def _printed(value: Any) -> float | None:
        number = TransitionalDiGuard._finite(value)
        if number is None:
            return None
        return float(f"{number:.2f}")

    @staticmethod
    def _finite(value: Any) -> float | None:
        if value is None or isinstance(value, bool):
            return None
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        return number if math.isfinite(number) else None
