from __future__ import annotations

import os
import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.composition import provisioners
from src.config import loader
from src.config.loader import Config
from src.config.markets import MarketSpec
from src.managers.persistence_manager import PersistenceManager
from src.trading.data_models import TradeDecision
from src.utils.market_registry import MarketRegistry
from src.utils.token_counter import CostStorage
from start import CompositionRoot
from tests.conftest import make_config, make_position

NAMED_PROFILES = ("classic", "current", "current+", "minimal")


def profile_config(tmp_path: Path, profiles: tuple[str, ...] = NAMED_PROFILES, *, executor: bool = False) -> Config:
    config_dir = tmp_path / "config"
    config_dir.mkdir(exist_ok=True)
    for name in loader.CONFIG_FILES:
        shutil.copy(loader.CONFIG_DIR / f"{name}.example", config_dir / name)
    trading = config_dir / "trading.ini"
    text = trading.read_text(encoding="utf-8")
    count = len(profiles)
    text = text.replace("crypto_pairs = BTC/USDC", "crypto_pairs = " + ", ".join(["BTC/USDC"] * count), 1)
    text = text.replace("timeframes = 4h", "timeframes = " + ", ".join(["4h"] * count), 1)
    text = text.replace("# pair_exchanges = binance", "pair_exchanges = " + ", ".join(["binance"] * count), 1)
    text = text.replace("# strategy_profiles = default", "strategy_profiles = " + ", ".join(profiles), 1)
    if executor:
        text = text.replace(
            "enabled = false\nurl = http://127.0.0.1:9199/decision",
            "enabled = true\nurl = http://127.0.0.1:9199/decision",
        )
    trading.write_text(text, encoding="utf-8")
    with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "k", "GOOGLE_STUDIO_API_KEY": "k"}, clear=True):
        return Config(config_paths=[config_dir / name for name in loader.CONFIG_FILES])


def root_for(config: Config) -> CompositionRoot:
    root = object.__new__(CompositionRoot)
    root.logger = MagicMock()
    root.config = config
    return root


def prepare_provisioning(monkeypatch, tmp_path: Path, root: CompositionRoot, shared: dict) -> list[tuple[MarketSpec, str]]:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(provisioners.chromadb, "PersistentClient", MagicMock())
    vector = MagicMock()
    vector.prune_aged_documents.return_value = {}
    monkeypatch.setattr(provisioners, "VectorMemoryService", MagicMock(return_value=vector))
    monkeypatch.setattr(provisioners, "DeepSeekClient", MagicMock())
    monkeypatch.setattr(provisioners, "GoogleAIClient", MagicMock())
    monkeypatch.setattr(
        root, "_provision_analyzer_layer", AsyncMock(return_value={"engine": MagicMock()}), raising=False
    )
    reg = MarketRegistry(tmp_path / "data", root.config.MARKET_TYPE, root.config.EXCHANGE_SANDBOX)
    resolved = [(spec, reg.market_id(spec)) for spec in root.config.MARKETS]
    return resolved


def seed_history(root: CompositionRoot, market_dir: Path, *, exit_price: float) -> None:
    seed = PersistenceManager(root.logger, data_dir=str(market_dir / "trading"))
    now = datetime.now(UTC)
    seed.save_trade_decision(TradeDecision(
        timestamp=now - timedelta(minutes=1), symbol="BTC/USDC", action="BUY",
        confidence="HIGH", price=100.0, quantity=1.0, quote_amount=100.0,
        execution_quality={"eligible": True, "paper": True},
    ))
    seed.save_trade_decision(TradeDecision(
        timestamp=now, symbol="BTC/USDC", action="CLOSE",
        confidence="HIGH", price=exit_price, quantity=1.0, fee=0.0, reasoning="close",
        execution_quality={"eligible": True, "paper": True},
    ))


async def provision_markets(root: CompositionRoot, resolved, shared: dict) -> list[dict]:
    markets = []
    for spec, market_id in resolved:
        reg = MarketRegistry(root.config.ROOT_DATA_DIR, root.config.MARKET_TYPE, root.config.EXCHANGE_SANDBOX)
        markets.append(await root._provision_market(
            spec, reg.market_dir(market_id), {}, {}, MagicMock(), shared
        ))
    return markets


def test_default_market_id_and_label_are_unchanged_while_named_profiles_get_new_ids():
    legacy = MarketSpec("BTC/USDC", "4h", "binance", "default")
    default = MarketSpec("BTC/USDC", "4h", "binance", "default", "default")
    assert legacy.market_id("spot", False) == default.market_id("spot", False)
    assert default.label() == "BTC/USDC 4h @ binance"
    ids = {default.market_id("spot", False)}
    for profile in NAMED_PROFILES:
        spec = MarketSpec("BTC/USDC", "4h", "binance", "default", profile)
        assert spec.market_id("spot", False) not in ids
        assert spec.label() == f"BTC/USDC 4h @ binance [{profile}]"
        ids.add(spec.market_id("spot", False))


@pytest.mark.parametrize("profile", NAMED_PROFILES)
def test_every_named_profile_fails_closed_with_the_executor_enabled(tmp_path, profile):
    with pytest.raises(RuntimeError, match="paper mode only"):
        profile_config(tmp_path, (profile,), executor=True)
    with pytest.raises(RuntimeError, match="paper mode only"):
        root_for(SimpleNamespace())._strategy_profile_policy(SimpleNamespace(
            STRATEGY_PROFILE=profile,
            EXECUTOR_API_ENABLED=True,
            MARKET=MarketSpec("BTC/USDC", "4h", "binance", "default", profile),
        ))


def test_default_profile_can_run_with_the_executor_enabled(tmp_path):
    config = profile_config(tmp_path, ("default",), executor=True)
    assert config.EXECUTOR_API_ENABLED is True
    assert config.STRATEGY_PROFILE == "default"
    assert CompositionRoot._strategy_profile_blocker(config) is None


def test_provisioning_layer_refuses_named_profile_with_the_executor_enabled(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    spec = MarketSpec("BTC/USDC", "4h", "binance", "default", "classic")
    config = make_config(
        CRYPTO_PAIR="BTC/USDC", STRATEGY_PROFILE="classic", MARKET=spec, EXECUTOR_API_ENABLED=True,
    )
    root = object.__new__(CompositionRoot)
    root.logger = MagicMock()
    root.config = config
    utils = root._provision_utilities()
    with pytest.raises(RuntimeError, match="paper mode only"):
        root._provision_trading_layer(config, utils, {"manager": MagicMock()})


def test_reload_guard_refuses_named_profiles_with_the_executor_enabled(tmp_path):
    candidate = SimpleNamespace(
        ROOT_DATA_DIR=str(tmp_path / "data"),
        MARKET_TYPE="spot",
        EXCHANGE_SANDBOX=False,
        SUPPORTED_EXCHANGES=["binance"],
        EXECUTOR_API_ENABLED=True,
        MARKETS=(MarketSpec("BTC/USDC", "4h", "binance", "default", "classic"),),
    )
    reg = MarketRegistry(tmp_path / "data", "spot", False)
    reason = CompositionRoot._market_change_blocker(reg, candidate)
    assert reason is not None
    assert "paper mode only" in reason
    assert "BTC/USDC 4h @ binance [classic]" in reason


async def test_reload_key_refuses_named_profiles_with_the_executor_enabled(tmp_path, monkeypatch):
    root = object.__new__(CompositionRoot)
    root.logger = MagicMock()
    primary = SimpleNamespace(request_reload=MagicMock(return_value=None))
    candidate = SimpleNamespace(
        ROOT_DATA_DIR=str(tmp_path / "data"),
        MARKET_TYPE="spot",
        EXCHANGE_SANDBOX=False,
        SUPPORTED_EXCHANGES=["binance"],
        EXECUTOR_API_ENABLED=True,
        MARKETS=(MarketSpec("BTC/USDC", "4h", "binance", "default", "minimal"),),
    )
    reg = MarketRegistry(tmp_path / "data", "spot", False)
    monkeypatch.setattr("start.Config", lambda: candidate)

    await root._reload_from_keyboard(reg, primary)

    primary.request_reload.assert_not_called()
    assert "paper mode only" in root.logger.warning.call_args.args[1]


async def test_named_profile_markets_keep_brain_history_wallets_and_guards_separate(tmp_path, monkeypatch):
    config = profile_config(tmp_path)
    root = root_for(config)
    resolved = prepare_provisioning(monkeypatch, tmp_path, root, None)
    shared = {
        "cost_storage": CostStorage(file_path=str(tmp_path / "costs.json")),
        "market_data_cache": object(),
        "shared_market_data_keys": CompositionRoot._shared_market_data_keys(resolved),
    }
    reg = MarketRegistry(tmp_path / "data", config.MARKET_TYPE, config.EXCHANGE_SANDBOX)
    legacy = MarketSpec("BTC/USDC", "4h", "binance", "default")
    default_id = reg.market_id(legacy)
    default_dir = reg.market_dir(default_id)
    seed_history(root, default_dir, exit_price=200.0)
    PersistenceManager(root.logger, data_dir=str(default_dir / "trading")).save_position(
        make_position(symbol="BTC/USDC", entry_price=100.0, quote_amount=500.0, paper=True)
    )
    reg.record_active([legacy])
    by_profile = {spec.strategy_profile: (spec, market_id) for spec, market_id in resolved}
    reg.record_active([spec for spec, _ in resolved])
    _, classic_id = by_profile["classic"]
    seed_history(root, reg.market_dir(classic_id), exit_price=110.0)
    PersistenceManager(root.logger, data_dir=str(reg.market_dir(classic_id) / "trading")).save_position(
        make_position(symbol="BTC/USDC", entry_price=100.0, quote_amount=1000.0, paper=True)
    )

    markets = await provision_markets(root, resolved, shared)

    assert [market["config"].STRATEGY_PROFILE for market in markets] == list(NAMED_PROFILES)
    assert shared["shared_market_data_keys"] == {("binance", "BTC/USDC", "4h")}
    assert all(market["market_data_cache"] is shared["market_data_cache"] for market in markets)
    chroma_paths = [entry.kwargs["path"] for entry in provisioners.chromadb.PersistentClient.call_args_list]
    assert len(chroma_paths) == len(set(chroma_paths)) == len(NAMED_PROFILES)
    assert all(
        Path(path).resolve().is_relative_to(reg.market_dir(market_id).resolve())
        for path, (_, market_id) in zip(chroma_paths, resolved, strict=True)
    )
    persistence_dirs = [market["trading"]["persistence"].data_dir for market in markets]
    assert len(set(persistence_dirs)) == len(NAMED_PROFILES)

    accounts = {market["config"].STRATEGY_PROFILE: market["trading"]["account"] for market in markets}
    assert all(account is not None and account.profile == profile for profile, account in accounts.items())
    assert len({id(account) for account in accounts.values()}) == len(NAMED_PROFILES)
    assert "default" not in accounts
    assert all(legacy.market_id("spot", False) not in account.report()["account"].get("open_positions", []) for account in accounts.values())
    assert accounts["classic"].get_current_capital() == pytest.approx(10010.0)
    assert accounts["classic"].get_allocated_capital() == pytest.approx(1000.0)
    assert accounts["classic"].get_available_capital() == pytest.approx(9010.0)
    assert len(accounts["classic"].open_positions()) == 1
    for peer in ("current", "current+", "minimal"):
        assert accounts[peer].get_current_capital() == pytest.approx(10000.0)
        assert accounts[peer].get_allocated_capital() == 0.0
        assert accounts[peer].get_available_capital() == pytest.approx(10000.0)
        assert accounts[peer].open_positions() == []
        assert accounts[peer].statistics.total_trades == 0
        assert accounts[peer].daily_realized_pnl() == 0.0
        assert accounts[peer].consecutive_losses() == 0
    assert accounts["classic"].daily_realized_pnl() == pytest.approx(10.0)
    statistics = {
        market["config"].STRATEGY_PROFILE: market["trading"]["statistics_service"] for market in markets
    }
    assert statistics["classic"].get_current_capital(10000.0) == pytest.approx(10010.0)
    assert statistics["current"].get_current_capital(10000.0) == pytest.approx(10000.0)
    assert statistics["current+"].get_current_capital(10000.0) == pytest.approx(10000.0)
    assert statistics["minimal"].get_current_capital(10000.0) == pytest.approx(10000.0)

    guards = {market["config"].STRATEGY_PROFILE: market["trading"]["strategy"].guard_pipeline.guard_names for market in markets}
    assert guards["classic"] == ["configured_symbol", "max_position_size"]
    assert guards["minimal"] == ["configured_symbol", "max_position_size"]
    assert guards["current"] == ["configured_symbol", "max_position_size", "transitional_di"]
    assert guards["current+"] == ["configured_symbol", "max_position_size", "transitional_di"]
    assert all(market["trading"]["strategy"].account is accounts[market["config"].STRATEGY_PROFILE] for market in markets)

    assert (default_dir / "trading" / "trade_history.db").exists()
    assert default_dir != reg.market_dir(classic_id)
    for market in markets:
        assert not (Path(market["trading"]["persistence"].data_dir) / "trade_history.db").samefile(
            default_dir / "trading" / "trade_history.db"
        )
    default_still = PersistenceManager(root.logger, data_dir=str(default_dir / "trading"))
    assert len(default_still.load_trade_history(limit=None)) == 2
    assert default_still.load_position() is not None


async def test_named_profiles_do_not_import_legacy_default_state(tmp_path, monkeypatch):
    config = profile_config(tmp_path)
    root = root_for(config)
    shared = {"cost_storage": CostStorage(file_path=str(tmp_path / "costs.json"))}
    resolved = prepare_provisioning(monkeypatch, tmp_path, root, shared)
    reg = MarketRegistry(tmp_path / "data", config.MARKET_TYPE, config.EXCHANGE_SANDBOX)
    legacy = MarketSpec("BTC/USDC", "4h", "binance", "default")
    default_id = reg.market_id(legacy)
    seed_history(root, reg.market_dir(default_id), exit_price=500.0)
    PersistenceManager(root.logger, data_dir=str(reg.market_dir(default_id) / "trading")).save_position(
        make_position(symbol="BTC/USDC", entry_price=100.0, quote_amount=500.0, paper=True)
    )
    reg.record_active([legacy])
    reg.record_active([spec for spec, _ in resolved])

    markets = await provision_markets(root, resolved, shared)

    acc = {market["config"].STRATEGY_PROFILE: market["trading"]["account"] for market in markets}
    assert set(acc) == set(NAMED_PROFILES)
    for profile in NAMED_PROFILES:
        account = acc[profile]
        assert account.get_current_capital() == pytest.approx(10000.0)
        assert account.open_positions() == []
        history = markets[NAMED_PROFILES.index(profile)]["trading"]["persistence"].load_trade_history(limit=None)
        assert history == []
        assert reg.market_dir(default_id) != reg.market_dir(resolved[NAMED_PROFILES.index(profile)][1])


def test_active_markets_provider_includes_strategy_profile(tmp_path):
    reg = MarketRegistry(tmp_path / "data", "spot", False)
    server = SimpleNamespace()
    bot = SimpleNamespace(
        running=True,
        config=SimpleNamespace(
            MARKET=MarketSpec("BTC/USDC", "4h", "binance", "default", "classic"),
            MARKET_TYPE="spot",
            EXCHANGE_SANDBOX=False,
            CRYPTO_PAIR="BTC/USDC",
            TIMEFRAME="4h",
            PROVIDER="googleai",
            STRATEGY_PROFILE="classic",
        ),
    )
    CompositionRoot._wire_settings_desk(server, reg, [bot])
    rows = server.active_markets_provider()
    assert rows == [{
        "market_id": bot.config.MARKET.market_id("spot", False),
        "pair": "BTC/USDC",
        "timeframe": "4h",
        "exchange": "binance",
        "provider": "googleai",
        "strategy_profile": "classic",
        "running": True,
    }]


def test_snapshot_cache_is_only_assigned_to_duplicate_market_groups():
    single = MarketSpec("BTC/USDC", "4h", "binance", "default")
    classic = MarketSpec("BTC/USDC", "4h", "binance", "default", "classic")
    other = MarketSpec("ETH/USDC", "4h", "binance", "default", "classic")
    assert CompositionRoot._shared_market_data_keys([(single, "a"), (other, "b")]) == set()
    assert CompositionRoot._shared_market_data_keys([(single, "a"), (classic, "b"), (other, "c")]) == {
        ("binance", "BTC/USDC", "4h")
    }
