from __future__ import annotations

from dataclasses import dataclass

DEFAULT_PROFILE = "default"
STRATEGY_PROFILES = ("default", "classic", "current", "current+", "minimal")
DIAGNOSTIC_EV_PROFILES = frozenset({"classic", "minimal"})
PAPER_ONLY_PROFILES = frozenset({"classic", "current", "current+", "minimal"})


@dataclass(frozen=True, slots=True)
class StrategyProfilePolicy:
    name: str
    ev_gate_enabled: bool
    nearest_tp_enforcement: bool
    transitional_di_enabled: bool
    paper_only: bool

    @property
    def ev_diagnostic_only(self) -> bool:
        return not self.ev_gate_enabled


def normalize_strategy_profile(value: object) -> str:
    if value is None:
        return DEFAULT_PROFILE
    text = str(value).strip().lower()
    if not text:
        return DEFAULT_PROFILE
    if text not in STRATEGY_PROFILES:
        raise ValueError(
            f"Unknown strategy profile {value!r}; expected one of: {', '.join(STRATEGY_PROFILES)}"
        )
    return text


def strategy_profile_policy(value: object) -> StrategyProfilePolicy:
    name = normalize_strategy_profile(value)
    diagnostic = name in DIAGNOSTIC_EV_PROFILES
    return StrategyProfilePolicy(
        name=name,
        ev_gate_enabled=not diagnostic,
        nearest_tp_enforcement=not diagnostic,
        transitional_di_enabled=not diagnostic,
        paper_only=name in PAPER_ONLY_PROFILES,
    )
