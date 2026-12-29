from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from src.utils.timeframe_validator import TimeframeValidator

AUTO_EXCHANGE = "auto"
DEFAULT_PROVIDER = "default"
DEFAULT_STRATEGY_PROFILE = "default"
STRATEGY_PROFILES: tuple[str, ...] = (DEFAULT_STRATEGY_PROFILE, "classic", "current", "current+", "minimal")
PAPER_ONLY_STRATEGY_PROFILES: frozenset[str] = frozenset({"classic", "current", "current+", "minimal"})
PAIRS_KEY = "crypto_pairs"
TIMEFRAMES_KEY = "timeframes"
EXCHANGES_KEY = "pair_exchanges"
PROVIDERS_KEY = "pair_providers"
STRATEGY_PROFILES_KEY = "strategy_profiles"
MARKET_KEYS: tuple[str, ...] = (PAIRS_KEY, TIMEFRAMES_KEY, EXCHANGES_KEY, PROVIDERS_KEY, STRATEGY_PROFILES_KEY)
_PAIR_PATTERN = re.compile(r"^[A-Z0-9]{1,20}/[A-Z0-9]{1,20}(:[A-Z0-9]{1,20})?$")
_EXCHANGE_PATTERN = re.compile(r"^[a-z0-9_]{1,40}$")


class MarketTableError(ValueError):
    def __init__(self, message: str, *, row: int | None = None, field: str | None = None) -> None:
        super().__init__(message)
        self.row = row
        self.field = field


@dataclass(frozen=True, slots=True)
class MarketSpec:
    pair: str
    timeframe: str
    exchange: str
    provider: str
    strategy_profile: str = DEFAULT_STRATEGY_PROFILE

    @property
    def timeframe_minutes(self) -> int:
        return TimeframeValidator.to_minutes(self.timeframe)

    @property
    def quote_currency(self) -> str:
        return self.pair.split("/", 1)[1].split(":", 1)[0]

    def resolved_provider(self, default_provider: str) -> str:
        return default_provider.lower() if self.provider == DEFAULT_PROVIDER else self.provider

    @property
    def is_paper_only(self) -> bool:
        return self.strategy_profile in PAPER_ONLY_STRATEGY_PROFILES

    def with_exchange(self, exchange_id: str) -> MarketSpec:
        return MarketSpec(self.pair, self.timeframe, exchange_id, self.provider, self.strategy_profile)

    def market_id(self, market_type: str, sandbox: bool) -> str:
        if self.exchange == AUTO_EXCHANGE:
            raise MarketTableError(f"{self.pair} {self.timeframe}: exchange is not resolved yet")
        material = [self.exchange, self.pair, self.timeframe, market_type, bool(sandbox)]
        if self.strategy_profile != DEFAULT_STRATEGY_PROFILE:
            material.append(self.strategy_profile)
        encoded = json.dumps(material, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def label(self) -> str:
        base = f"{self.pair} {self.timeframe} @ {self.exchange}"
        if self.strategy_profile == DEFAULT_STRATEGY_PROFILE:
            return base
        return f"{base} [{self.strategy_profile}]"


class MarketTable:
    @staticmethod
    def split(value: str) -> list[str]:
        return [item.strip() for item in value.split(",")]

    @classmethod
    def parse(
        cls,
        raw: Mapping[str, str | None],
        supported_exchanges: Sequence[str],
        providers: Iterable[str],
    ) -> tuple[MarketSpec, ...]:
        columns: dict[str, list[str] | None] = {}
        for key in MARKET_KEYS:
            value = raw.get(key)
            if value is None:
                if key in (PAIRS_KEY, TIMEFRAMES_KEY):
                    raise MarketTableError(f"[general] {key} is required", field=key)
                columns[key] = None
                continue
            if not str(value).strip():
                raise MarketTableError(f"[general] {key} is present but empty", field=key)
            columns[key] = cls.split(str(value))
        pairs = columns[PAIRS_KEY] or []
        for key in MARKET_KEYS[1:]:
            column = columns[key]
            if column is not None and len(column) != len(pairs):
                raise MarketTableError(
                    f"[general] {key} has {len(column)} entries but {PAIRS_KEY} has {len(pairs)}",
                    field=key,
                )
        rows = [
            {
                "pair": pairs[index],
                "timeframe": (columns[TIMEFRAMES_KEY] or [])[index],
                "exchange": (columns[EXCHANGES_KEY] or [AUTO_EXCHANGE] * len(pairs))[index],
                "provider": (columns[PROVIDERS_KEY] or [DEFAULT_PROVIDER] * len(pairs))[index],
                "strategy_profile": (columns[STRATEGY_PROFILES_KEY] or [DEFAULT_STRATEGY_PROFILE] * len(pairs))[index],
            }
            for index in range(len(pairs))
        ]
        return cls.validate_rows(rows, supported_exchanges, providers)

    @classmethod
    def validate_rows(
        cls,
        rows: Sequence[Mapping[str, object]],
        supported_exchanges: Sequence[str],
        providers: Iterable[str],
    ) -> tuple[MarketSpec, ...]:
        if not rows:
            raise MarketTableError("At least one market is required", field=PAIRS_KEY)
        supported = [str(item).strip().lower() for item in supported_exchanges]
        known_providers = {str(item).lower() for item in providers}
        specs: list[MarketSpec] = []
        seen: dict[tuple[str, str, str, str], int] = {}
        for index, row in enumerate(rows, start=1):
            spec = MarketSpec(
                pair=cls._pair(row.get("pair"), index),
                timeframe=cls._timeframe(row.get("timeframe"), index),
                exchange=cls._exchange(row.get("exchange"), index, supported),
                provider=cls._provider(row.get("provider"), index, known_providers),
                strategy_profile=cls._strategy_profile(row.get("strategy_profile", DEFAULT_STRATEGY_PROFILE), index),
            )
            key = (spec.pair, spec.timeframe, spec.exchange, spec.strategy_profile)
            if key in seen:
                raise MarketTableError(
                    f"Row {index} repeats row {seen[key]} ({spec.label()}); "
                    "one exchange, pair, timeframe and strategy profile may run only once",
                    row=index,
                    field="pair",
                )
            seen[key] = index
            specs.append(spec)
        return tuple(specs)

    @staticmethod
    def serialize(specs: Sequence[MarketSpec]) -> dict[str, str]:
        return {
            PAIRS_KEY: ", ".join(spec.pair for spec in specs),
            TIMEFRAMES_KEY: ", ".join(spec.timeframe for spec in specs),
            EXCHANGES_KEY: ", ".join(spec.exchange for spec in specs),
            PROVIDERS_KEY: ", ".join(spec.provider for spec in specs),
            STRATEGY_PROFILES_KEY: ", ".join(spec.strategy_profile for spec in specs),
        }

    @staticmethod
    def analyses_per_day(spec: MarketSpec) -> float:
        return 1440 / spec.timeframe_minutes

    @staticmethod
    def _text(value: object, index: int, field: str) -> str:
        if value is None or not isinstance(value, str) or not value.strip():
            raise MarketTableError(f"Row {index}: {field} is empty", row=index, field=field)
        text = value.strip()
        if any(ord(char) < 32 or char in ",;#=[]" for char in text):
            raise MarketTableError(f"Row {index}: {field} contains a forbidden character", row=index, field=field)
        return text

    @classmethod
    def _pair(cls, value: object, index: int) -> str:
        pair = cls._text(value, index, "pair").upper()
        if not _PAIR_PATTERN.match(pair):
            raise MarketTableError(
                f"Row {index}: pair {pair!r} must look like BASE/QUOTE (e.g. BTC/USDC)", row=index, field="pair"
            )
        return pair

    @classmethod
    def _timeframe(cls, value: object, index: int) -> str:
        text = cls._text(value, index, "timeframe")
        try:
            return TimeframeValidator.validate_and_normalize(text)
        except ValueError as exc:
            raise MarketTableError(f"Row {index}: {exc}", row=index, field="timeframe") from exc

    @classmethod
    def _exchange(cls, value: object, index: int, supported: Sequence[str]) -> str:
        exchange = cls._text(value, index, "exchange").lower()
        if exchange == AUTO_EXCHANGE:
            return exchange
        if not _EXCHANGE_PATTERN.match(exchange) or exchange not in supported:
            raise MarketTableError(
                f"Row {index}: exchange {exchange!r} is not in [exchanges] supported ({', '.join(supported)})",
                row=index,
                field="exchange",
            )
        return exchange

    @classmethod
    def _provider(cls, value: object, index: int, providers: set[str]) -> str:
        provider = cls._text(value, index, "provider").lower()
        if provider != DEFAULT_PROVIDER and provider not in providers:
            raise MarketTableError(
                f"Row {index}: provider {provider!r} is unknown ({', '.join(sorted(providers))})",
                row=index,
                field="provider",
            )
        return provider

    @classmethod
    def _strategy_profile(cls, value: object, index: int) -> str:
        profile = cls._text(value, index, "strategy_profile").lower()
        if profile not in STRATEGY_PROFILES:
            raise MarketTableError(
                f"Row {index}: strategy_profile {profile!r} is unknown ({', '.join(STRATEGY_PROFILES)})",
                row=index,
                field="strategy_profile",
            )
        return profile
