from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.config.markets import DEFAULT_PROVIDER, DEFAULT_STRATEGY_PROFILE, MarketSpec
from src.utils.market_registry import MarketRegistry

DATA_ROOT = Path("data")
PRE_MARKET_LEDGER: dict[str, Any] = {"market_id": None, "pair": "BTC/USDC", "timeframe": "4h"}


@dataclass(frozen=True, slots=True)
class MarketLocation:
    root: Path
    market_id: str
    market_dir: Path
    info: dict[str, Any]

    @property
    def trading_dir(self) -> Path:
        return self.market_dir / "trading"

    @property
    def pair(self) -> str:
        return str(self.info.get("pair", ""))

    @property
    def timeframe(self) -> str:
        return str(self.info.get("timeframe", ""))

    @property
    def spec(self) -> MarketSpec:
        exchange = str(self.info.get("exchange") or "auto")
        profile = str(self.info.get("strategy_profile") or DEFAULT_STRATEGY_PROFILE)
        return MarketSpec(self.pair, self.timeframe, exchange, DEFAULT_PROVIDER, profile)


class MarketPaths:
    @staticmethod
    def root() -> Path:
        return Path(DATA_ROOT)

    @classmethod
    def locate(cls, selector: str | None, root: Path | None = None) -> MarketLocation:
        base = Path(root) if root is not None else cls.root()
        registry = MarketRegistry(base, "spot", False)
        market_id = registry.select(selector)
        info = registry.known_markets().get(market_id, {})
        return MarketLocation(base, market_id, registry.market_dir(market_id), dict(info))

    @classmethod
    def trading_dir(cls, selector: str | None, root: Path | None = None) -> Path:
        return cls.locate(selector, root).trading_dir

    @staticmethod
    def identity(data_dir: Path) -> dict[str, Any] | None:
        data_dir = Path(data_dir)
        manifest_path = data_dir / "manifest.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            market = manifest.get("market")
            if isinstance(market, dict):
                return {key: market.get(key) for key in ("market_id", "pair", "timeframe")}
            source = Path(str(manifest.get("source", "")).replace("\\", "/"))
            if source.name == "trading" and source.parent.parent.name != "markets":
                return dict(PRE_MARKET_LEDGER)
            return None
        parts = data_dir.parts
        if len(parts) >= 3 and parts[-1] == "trading" and parts[-3] == "markets":
            info = MarketRegistry(data_dir.parents[2], "spot", False).known_markets().get(parts[-2])
            info = info if isinstance(info, dict) else {}
            return {"market_id": parts[-2], "pair": info.get("pair"), "timeframe": info.get("timeframe")}
        return None

    @staticmethod
    def costs_path(trading_dir: Path) -> Path:
        local = trading_dir / "api_costs.json"
        parts = trading_dir.parts
        if local.exists() or len(parts) < 3 or parts[-1] != "trading" or parts[-3] != "markets":
            return local
        return trading_dir.parents[2] / "trading" / "api_costs.json"

    @staticmethod
    def report_lookup_error(error: LookupError) -> None:
        print(f"Error: {error}", file=sys.stderr)
