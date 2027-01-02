from __future__ import annotations

import hashlib
import json
import os
import shutil
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import chromadb
import pytest

from src.composition import provisioners
from src.config import loader
from src.config.loader import Config
from src.config.markets import MarketSpec
from src.managers.persistence_manager import PersistenceManager
from src.trading.data_models import TradeDecision
from src.trading.vector_memory import brain_store_path
from src.utils.market_registry import MarketRegistry
from src.utils.token_counter import CostStorage
from start import CompositionRoot

PROFILES = ("classic", "current", "minimal+", "minimal")
BASE_PRICES = {"classic": 100.0, "current": 200.0, "minimal+": 400.0, "minimal": 300.0}
PROFIT_PCT = {"classic": 0.05, "current": 0.10, "minimal+": 0.12, "minimal": 0.15}
LEGACY_MARKER_PRICE = 77777.0


def _profile_config(tmp_path: Path) -> Config:
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    for name in loader.CONFIG_FILES:
        shutil.copy(loader.CONFIG_DIR / f"{name}.example", config_dir / name)
    trading = config_dir / "trading.ini"
    lines = trading.read_text(encoding="utf-8").splitlines()
    replacements = {
        "crypto_pairs = BTC/USDC": "crypto_pairs = BTC/USDC, BTC/USDC, BTC/USDC, BTC/USDC",
        "timeframes = 4h": "timeframes = 4h, 4h, 4h, 4h",
        "# pair_exchanges = binance": "pair_exchanges = binance, binance, binance, binance",
        "# pair_providers = default": "pair_providers = default, default, default, default",
        "# strategy_profiles = default": "strategy_profiles = classic, current, minimal+, minimal",
    }
    trading.write_text(
        "\n".join(replacements.get(line, line) for line in lines) + "\n",
        encoding="utf-8",
    )
    with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "k", "GOOGLE_STUDIO_API_KEY": "k"}, clear=True):
        return Config(config_paths=[config_dir / name for name in loader.CONFIG_FILES])


def _snapshot(directory: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(directory)): path.read_bytes()
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def _positions_payload(market_dir: Path) -> object:
    path = market_dir / "trading" / "positions.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _seed_legacy_default(tmp_path: Path) -> tuple[str, Path]:
    spec = MarketSpec("BTC/USDC", "4h", "binance", "default")
    legacy_id = spec.market_id("spot", False)
    expected = hashlib.sha256(
        json.dumps(["binance", "BTC/USDC", "4h", "spot", False], separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert legacy_id == expected
    trading = tmp_path / "data" / "markets" / legacy_id / "trading"
    trading.mkdir(parents=True)
    persistence = PersistenceManager(MagicMock(), data_dir=str(trading))
    persistence.save_trade_decision(TradeDecision(
        timestamp=datetime(2026, 1, 1, tzinfo=UTC), symbol="BTC/USDC", action="BUY",
        confidence="HIGH", price=LEGACY_MARKER_PRICE, quantity=1.0, quote_amount=LEGACY_MARKER_PRICE,
        execution_quality={"eligible": True, "paper": True},
    ))
    persistence.save_trade_decision(TradeDecision(
        timestamp=datetime(2026, 1, 1, 4, tzinfo=UTC), symbol="BTC/USDC", action="CLOSE_LONG",
        confidence="HIGH", price=LEGACY_MARKER_PRICE, quantity=1.0, fee=0.0, reasoning="legacy close",
        execution_quality={"eligible": True, "paper": True},
    ))
    persistence.save_position(None, strict=True)
    brain_dir = Path(brain_store_path(str(trading.parent), "BTC/USDC", "4h"))
    brain_dir.mkdir(parents=True)
    (brain_dir / "legacy_marker.txt").write_text("untouched", encoding="utf-8")
    return legacy_id, trading.parent


def _root(config: Config) -> CompositionRoot:
    root = object.__new__(CompositionRoot)
    root.logger = MagicMock()
    root.config = config
    return root


def _cycle(signal: str, entry: float, *, profile: str, ev_side: str | None = None) -> dict:
    if signal in ("BUY", "SELL"):
        side = "LONG" if signal == "BUY" else "SHORT"
        stop = entry * (0.95 if side == "LONG" else 1.05)
        take = entry * (1.10 if side == "LONG" else 0.90)
    else:
        stop, take = None, None
    result = {
        "current_price": entry,
        "analysis": {
            "signal": signal,
            "confidence": 80,
            "entry_price": entry,
            "stop_loss": stop,
            "take_profit": take,
            "position_size": 0.05,
            "reasoning": f"{profile} {signal}",
            "risk_reward_ratio": 2.0,
            "trend": {
                "direction": "BULLISH" if signal != "SELL" else "BEARISH",
                "strength_primary": 30,
                "timeframe_alignment": "ALIGNED",
            },
            "confluence_factors": {
                "trend_alignment": 60,
                "momentum_strength": 60,
                "volume_support": 60,
                "pattern_quality": 60,
                "support_resistance_strength": 60,
            },
        },
        "technical_data": {
            "atr": entry * 0.02,
            "atr_percent": 2.0,
            "adx": 15.0,
            "choppiness": 20.0,
            "plus_di": 20.0,
            "minus_di": 22.0,
            "rsi": 55.0,
            "vwap": entry,
            "mfi": 50.0,
            "cmf": 0.0,
            "bb_percent_b": 0.5,
        },
    }
    if signal in ("BUY", "SELL"):
        side = ev_side or ("LONG" if signal == "BUY" else "SHORT")
        result["ev_scenarios"] = [{
            "side": side,
            "entry_price": entry,
            "stop_loss": stop,
            "take_profit": take,
            "size_fraction": 0.05,
            "p_win": 0.70,
        }]
    return result


@pytest.fixture
def offline(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(provisioners, "DeepSeekClient", MagicMock())
    monkeypatch.setattr(provisioners, "GoogleAIClient", MagicMock())
    real_persistent = chromadb.PersistentClient

    def persistent(path: str, **kwargs):
        settings = chromadb.config.Settings(anonymized_telemetry=False, allow_reset=True)
        return real_persistent(path=path, settings=settings)

    monkeypatch.setattr(provisioners.chromadb, "PersistentClient", persistent)


async def _provision(root, config, reg, shared, profile):
    spec = next(item for item in config.MARKETS if item.strategy_profile == profile)
    market_id = reg.market_id(spec)
    market = await root._provision_market(spec, reg.market_dir(market_id), {}, {}, MagicMock(), shared)
    strategy = market["trading"]["strategy"]
    strategy.post_mortem_service = SimpleNamespace(
        analyze_closed_trade=AsyncMock(return_value=SimpleNamespace(confirmed=True))
    )
    return market_id, market, strategy


async def test_three_btc_usdc_4h_profiles_keep_own_long_short_flat_and_brain_across_reopen(
    tmp_path, monkeypatch, offline
):
    config = _profile_config(tmp_path)
    assert [spec.strategy_profile for spec in config.MARKETS] == list(PROFILES)
    assert [spec.label() for spec in config.MARKETS] == [
        "BTC/USDC 4h @ binance [classic]",
        "BTC/USDC 4h @ binance [current]",
        "BTC/USDC 4h @ binance [minimal+]",
        "BTC/USDC 4h @ binance [minimal]",
    ]
    legacy_id, legacy_dir = _seed_legacy_default(tmp_path)
    legacy_before = _snapshot(legacy_dir)

    reg = MarketRegistry(tmp_path / "data", config.MARKET_TYPE, config.EXCHANGE_SANDBOX)
    reg.record_active(list(config.MARKETS))
    shared = {"cost_storage": CostStorage(file_path=str(tmp_path / "costs.json"))}
    root = _root(config)
    monkeypatch.setattr(root, "_provision_analyzer_layer", AsyncMock(return_value={"engine": MagicMock()}), raising=False)

    markets: dict[str, dict] = {}
    for profile in PROFILES:
        market_id, market, strategy = await _provision(root, config, reg, shared, profile)
        markets[profile] = {
            "id": market_id,
            "market": market,
            "strategy": strategy,
            "market_dir": reg.market_dir(market_id),
        }
        assert market["config"].STRATEGY_PROFILE == profile
        assert market["config"].MARKET.strategy_profile == profile
        assert market["config"].DATA_DIR == str(reg.market_dir(market_id))
        assert strategy.strategy_profile == profile
        assert strategy.current_position is None
        assert strategy.persistence.load_position() is None
        assert _positions_payload(reg.market_dir(market_id)) is None
        assert strategy.persistence.sqlite_history.count() == 0
        assert strategy.brain_service.vector_memory.trade_count == 0
        assert market["trading"]["account"].profile == profile
        brain = Path(brain_store_path(str(reg.market_dir(market_id)), "BTC/USDC", "4h"))
        assert brain.is_dir() and brain.parent == reg.market_dir(market_id) / "trading"
    assert len({row["id"] for row in markets.values()}) == len(PROFILES)
    assert legacy_id not in {row["id"] for row in markets.values()}
    assert len({id(row["market"]["trading"]["account"]) for row in markets.values()}) == len(PROFILES)
    active = {mid: info for mid, info in reg.known_markets().items()}
    assert {active[mid]["strategy_profile"] for mid in active} == set(PROFILES)

    for profile in PROFILES:
        strategy = markets[profile]["strategy"]
        base = BASE_PRICES[profile]
        persistence = strategy.persistence

        long_decision = await strategy.process_analysis(
            _cycle("BUY", base, profile=profile), "BTC/USDC", market_price=base
        )
        assert long_decision is not None and long_decision.action == "BUY"
        assert strategy.current_position is not None
        assert strategy.current_position.direction == "LONG"
        assert strategy.current_position.paper is True
        persisted = json.loads(
            (markets[profile]["market_dir"] / "trading" / "positions.json").read_text(encoding="utf-8")
        )
        assert persisted["direction"] == "LONG" and persisted["symbol"] == "BTC/USDC"
        assert persistence.sqlite_history.count(action="BUY") == 1

        close_price = base * (1.0 + PROFIT_PCT[profile])
        await strategy.process_analysis(
            _cycle("CLOSE", close_price, profile=profile), "BTC/USDC", market_price=close_price
        )
        assert strategy.current_position is None
        assert persistence.load_position() is None
        assert _positions_payload(markets[profile]["market_dir"]) is None
        actions = [row["action"] for row in persistence.sqlite_history.query(limit=100, order="ASC")]
        assert actions == ["BUY", "CLOSE_LONG"]
        assert persistence.sqlite_history.count(action="CLOSE_LONG") == 1
        vector = strategy.brain_service.vector_memory
        assert vector.trade_count == 1
        experiences = vector.get_all_experiences(limit=10)
        assert len(experiences) == 1 and experiences[0].metadata["direction"] == "LONG"

        short_decision = await strategy.process_analysis(
            _cycle("SELL", base, profile=profile), "BTC/USDC", market_price=base
        )
        assert short_decision is not None and short_decision.action == "SELL"
        assert strategy.current_position is not None
        assert strategy.current_position.direction == "SHORT"
        persisted = json.loads(
            (markets[profile]["market_dir"] / "trading" / "positions.json").read_text(encoding="utf-8")
        )
        assert persisted["direction"] == "SHORT"

    reopened_root = _root(config)
    monkeypatch.setattr(reopened_root, "_provision_analyzer_layer", AsyncMock(return_value={"engine": MagicMock()}), raising=False)
    reopened_shared = {"cost_storage": CostStorage(file_path=str(tmp_path / "costs.json"))}
    reopened: dict[str, dict] = {}
    for profile in PROFILES:
        market_id, market, strategy = await _provision(reopened_root, config, reg, reopened_shared, profile)
        reopened[profile] = {"strategy": strategy, "market": market}
        assert market_id == markets[profile]["id"]
        assert strategy.current_position is not None
        assert strategy.current_position.direction == "SHORT"
        assert strategy.current_position.symbol == "BTC/USDC"
        assert strategy.current_position.paper is True
        vector = strategy.brain_service.vector_memory
        assert vector.trade_count == 1
        experiences = vector.get_all_experiences(limit=10)
        assert [item.metadata["direction"] for item in experiences] == ["LONG"]
        account = market["trading"]["account"]
        assert account.profile == profile
        report = account.report()
        assert report["stats"]["total_trades"] == 1
        assert {pair["profile"] for pair in report["pairs"]} == {profile}
        assert account.get_current_capital() > account.initial_capital

    for profile in PROFILES:
        strategy = reopened[profile]["strategy"]
        base = BASE_PRICES[profile]
        persistence = strategy.persistence
        close_price = base * (1.0 - PROFIT_PCT[profile])
        await strategy.process_analysis(
            _cycle("CLOSE", close_price, profile=profile), "BTC/USDC", market_price=close_price
        )
        assert strategy.current_position is None
        assert strategy.persistence.load_position() is None
        assert _positions_payload(markets[profile]["market_dir"]) is None
        rows = persistence.sqlite_history.query(limit=100, order="ASC")
        assert [row["action"] for row in rows] == ["BUY", "CLOSE_LONG", "SELL", "CLOSE_SHORT"]
        low, high = base * 0.75, base * 1.40
        assert all(low <= float(row["price"]) <= high for row in rows)
        assert LEGACY_MARKER_PRICE not in [float(row["price"]) for row in rows]
        vector = strategy.brain_service.vector_memory
        assert vector.trade_count == 2
        experiences = vector.get_all_experiences(limit=10)
        assert {item.metadata["direction"] for item in experiences} == {"LONG", "SHORT"}
        expected_pct = PROFIT_PCT[profile] * 100.0
        assert all(abs(float(item.metadata["pnl_pct"]) - expected_pct) < 1.5 for item in experiences)
        assert Path(strategy.config.DATA_DIR) == markets[profile]["market_dir"]

    assert _snapshot(legacy_dir) == legacy_before
    assert legacy_id not in {item["id"] for item in markets.values()}
