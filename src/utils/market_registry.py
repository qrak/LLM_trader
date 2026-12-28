from __future__ import annotations

import json
import os
import tempfile
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.config.markets import AUTO_EXCHANGE, DEFAULT_STRATEGY_PROFILE, MarketSpec


class MarketRegistry:
    INDEX_VERSION = 1

    def __init__(
        self,
        root_data_dir: str | os.PathLike[str],
        market_type: str,
        sandbox: bool,
        supported_exchanges: list[str] | tuple[str, ...] | None = None,
    ) -> None:
        self.root = Path(root_data_dir) / "markets"
        self.index_path = self.root / "index.json"
        self.market_type = market_type
        self.sandbox = bool(sandbox)
        self.supported_exchanges = (
            None if supported_exchanges is None else {item.strip().lower() for item in supported_exchanges}
        )
        self._lock = threading.Lock()

    def auto_key(self, spec: MarketSpec) -> str:
        return json.dumps([spec.pair, spec.timeframe, self.market_type, self.sandbox], separators=(",", ":"))

    def pinned_exchange(self, spec: MarketSpec) -> str | None:
        if spec.exchange != AUTO_EXCHANGE:
            return spec.exchange
        value = self.load().get("auto", {}).get(self.auto_key(spec))
        if not isinstance(value, str) or not value:
            return None
        if self.supported_exchanges is not None and value not in self.supported_exchanges:
            return None
        return value

    def pin_auto(self, spec: MarketSpec, exchange_id: str) -> None:
        with self._lock:
            index = self.load()
            index.setdefault("auto", {})[self.auto_key(spec)] = exchange_id
            self._write(index)

    def market_id(self, spec: MarketSpec) -> str:
        return spec.market_id(self.market_type, self.sandbox)

    def market_dir(self, market_id: str) -> Path:
        if len(market_id) != 64 or any(char not in "0123456789abcdef" for char in market_id):
            raise ValueError(f"invalid market id {market_id!r}")
        return self.root / market_id

    def record_active(self, specs: list[MarketSpec]) -> None:
        with self._lock:
            index = self.load()
            known = index.setdefault("markets", {})
            now = datetime.now(UTC).isoformat()
            for spec in specs:
                known[self.market_id(spec)] = {
                    "pair": spec.pair,
                    "timeframe": spec.timeframe,
                    "exchange": spec.exchange,
                    "strategy_profile": spec.strategy_profile,
                    "market_type": self.market_type,
                    "sandbox": self.sandbox,
                    "last_active": now,
                }
            index["active"] = [self.market_id(spec) for spec in specs]
            self._write(index)

    def known_markets(self) -> dict[str, dict[str, Any]]:
        markets = self.load().get("markets", {})
        return markets if isinstance(markets, dict) else {}

    def last_active(self) -> list[str]:
        active = self.load().get("active", [])
        return [item for item in active if isinstance(item, str)] if isinstance(active, list) else []

    def has_open_position(self, market_id: str) -> bool:
        path = self.market_dir(market_id) / "trading" / "positions.json"
        try:
            return json.loads(path.read_text(encoding="utf-8")) is not None
        except FileNotFoundError:
            return False
        except (OSError, ValueError):
            return True

    def removal_blockers(
        self,
        candidates: tuple[MarketSpec, ...] | list[MarketSpec],
        target: MarketRegistry | None = None,
    ) -> list[str]:
        target = target or self
        keep: set[str] = set()
        if target.root.resolve() == self.root.resolve():
            for spec in candidates:
                exchange_id = target.pinned_exchange(spec)
                if exchange_id is not None:
                    keep.add(target.market_id(spec.with_exchange(exchange_id)))
        known = self.known_markets()
        blockers = []
        for market_id in self.last_active():
            if market_id in keep or not self.has_open_position(market_id):
                continue
            blockers.append(self._label(market_id, known))
        return blockers

    def select(self, selector: str | None) -> str:
        known = self.known_markets()
        active = self.last_active() or list(known)
        if not active:
            raise LookupError(f"No market is recorded in {self.index_path}; start the bot or run the migrator first")
        if selector is None:
            if len(active) == 1:
                return active[0]
            raise LookupError("Several markets are recorded; pass --market with one of: " + self.describe(active))
        wanted = " ".join(selector.replace("@", " @ ").split()).upper()
        candidates = list(dict.fromkeys(active + [mid for mid in known if mid not in active]))
        exact = [
            market_id for market_id in candidates
            if market_id == selector.lower() or self._label(market_id, known).upper() == wanted
        ]
        matches = exact or [
            market_id for market_id in candidates
            if market_id.startswith(selector.lower()) or self._label(market_id, known).upper().startswith(wanted)
        ]
        unique = list(dict.fromkeys(matches))
        if len(unique) != 1:
            raise LookupError(f"--market {selector!r} matches {len(unique)} markets; known: " + self.describe(list(known)))
        return unique[0]

    def describe(self, market_ids: list[str]) -> str:
        known = self.known_markets()
        return "; ".join(f"{market_id[:12]} = {self._label(market_id, known)}" for market_id in market_ids)

    @staticmethod
    def _label(market_id: str, known: dict[str, dict[str, Any]]) -> str:
        info = known.get(market_id, {})
        label = f"{info.get('pair', '?')} {info.get('timeframe', '?')} @ {info.get('exchange', '?')}"
        profile = info.get("strategy_profile") or DEFAULT_STRATEGY_PROFILE
        if profile == DEFAULT_STRATEGY_PROFILE:
            return label
        return f"{label} [{profile}]"

    def load(self) -> dict[str, Any]:
        try:
            raw = json.loads(self.index_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {"version": self.INDEX_VERSION}
        if not isinstance(raw, dict):
            raise TypeError(f"{self.index_path} is not a JSON object")
        return raw

    def _write(self, index: dict[str, Any]) -> None:
        index["version"] = self.INDEX_VERSION
        self.root.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".index.", suffix=".json", dir=self.root)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(index, handle, indent=2, sort_keys=True)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, self.index_path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
