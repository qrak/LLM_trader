import asyncio
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import src.composition.provisioners as provisioners
from src.config import loader
from src.config.loader import Config
from src.config.markets import MarketSpec
from src.managers.persistence_manager import PersistenceManager
from src.notifiers.notifier import DiscordNotifier
from src.trading.data_models import TradeDecision
from src.utils.market_registry import MarketRegistry
from src.utils.timeframe_validator import TimeframeValidator
from src.utils.token_counter import CostStorage
from start import CompositionRoot

BTC = MarketSpec("BTC/USDC", "4h", "binance", "default")
ETH_AUTO = MarketSpec("ETH/USDC", "1h", "auto", "default")


@pytest.fixture(autouse=True)
def fast_market_supervision(monkeypatch):
    monkeypatch.setattr("start.MARKET_SUPERVISION_SECONDS", 0.05)


def registry(tmp_path: Path) -> MarketRegistry:
    return MarketRegistry(tmp_path / "data", "spot", False)


def open_position(reg: MarketRegistry, spec: MarketSpec, payload: str = "{\"symbol\": \"x\"}") -> str:
    market_id = reg.market_id(spec)
    target = reg.market_dir(market_id) / "trading"
    target.mkdir(parents=True, exist_ok=True)
    (target / "positions.json").write_text(payload, encoding="utf-8")
    return market_id


def test_auto_pins_once_and_market_dirs_reject_foreign_ids(tmp_path):
    reg = registry(tmp_path)
    assert reg.pinned_exchange(ETH_AUTO) is None
    reg.pin_auto(ETH_AUTO, "kucoin")
    assert registry(tmp_path).pinned_exchange(ETH_AUTO) == "kucoin"
    assert reg.pinned_exchange(BTC) == "binance"
    with pytest.raises(ValueError, match="invalid market id"):
        reg.market_dir("../../etc")


def test_removing_a_market_with_an_open_position_is_blocked(tmp_path):
    reg = registry(tmp_path)
    eth = ETH_AUTO.with_exchange("binance")
    reg.record_active([BTC, eth])
    open_position(reg, eth)
    assert reg.removal_blockers([BTC]) == ["ETH/USDC 1h @ binance"]
    assert reg.removal_blockers([BTC, eth]) == []
    assert reg.removal_blockers([MarketSpec("ETH/USDC", "1h", "binance", "deepseek")]) == []


def test_an_unreadable_position_file_blocks_removal(tmp_path):
    reg = registry(tmp_path)
    reg.record_active([BTC])
    open_position(reg, BTC, payload="{broken")
    assert reg.removal_blockers([]) == ["BTC/USDC 4h @ binance"]
    open_position(reg, BTC, payload="null")
    assert reg.removal_blockers([]) == []


def composition_root(tmp_path: Path, markets: tuple[MarketSpec, ...]) -> CompositionRoot:
    root = object.__new__(CompositionRoot)
    root.logger = MagicMock()
    root.config = SimpleNamespace(
        ROOT_DATA_DIR=str(tmp_path / "data"), MARKET_TYPE="spot", EXCHANGE_SANDBOX=False, MARKETS=markets,
        SUPPORTED_EXCHANGES=["binance", "kucoin"],
    )
    return root


async def test_resolution_pins_auto_and_keeps_explicit_exchanges(tmp_path):
    root = composition_root(tmp_path, (BTC, ETH_AUTO))
    exchanges = MagicMock()
    exchanges.find_symbol_exchange = AsyncMock(return_value=(MagicMock(), "kucoin"))

    reg, resolved = await root._resolve_markets(exchanges)

    assert [spec for spec, _ in resolved] == [BTC, ETH_AUTO.with_exchange("kucoin")]
    exchanges.find_symbol_exchange.assert_awaited_once_with("ETH/USDC")
    assert reg.last_active() == [market_id for _, market_id in resolved]
    _, again = await root._resolve_markets(exchanges)
    assert again == resolved
    exchanges.find_symbol_exchange.assert_awaited_once()


async def test_two_rows_resolving_to_one_market_refuse_to_start(tmp_path):
    root = composition_root(tmp_path, (BTC, MarketSpec("BTC/USDC", "4h", "auto", "deepseek")))
    exchanges = MagicMock()
    exchanges.find_symbol_exchange = AsyncMock(return_value=(MagicMock(), "binance"))

    with pytest.raises(RuntimeError, match="rows 1 and 2"):
        await root._resolve_markets(exchanges)


async def test_an_unresolvable_auto_row_is_skipped_but_not_all_rows(tmp_path):
    exchanges = MagicMock()
    exchanges.find_symbol_exchange = AsyncMock(return_value=(None, None))
    _, resolved = await composition_root(tmp_path, (BTC, ETH_AUTO))._resolve_markets(exchanges)
    assert [spec for spec, _ in resolved] == [BTC]
    with pytest.raises(RuntimeError, match="No configured market"):
        await composition_root(tmp_path, (ETH_AUTO,))._resolve_markets(exchanges)


async def test_a_dropped_market_with_an_open_position_refuses_to_start(tmp_path):
    eth = ETH_AUTO.with_exchange("binance")
    reg = registry(tmp_path)
    reg.record_active([BTC, eth])
    open_position(reg, eth)

    with pytest.raises(RuntimeError, match="ETH/USDC 1h @ binance"):
        await composition_root(tmp_path, (BTC,))._resolve_markets(MagicMock())


def two_market_config(tmp_path: Path) -> Config:
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    for name in loader.CONFIG_FILES:
        shutil.copy(loader.CONFIG_DIR / f"{name}.example", config_dir / name)
    trading = config_dir / "trading.ini"
    text = trading.read_text(encoding="utf-8")
    text = text.replace("crypto_pairs = BTC/USDC", "crypto_pairs = BTC/USDC, ETH/USDC")
    text = text.replace("timeframes = 4h", "timeframes = 4h, 1h")
    text = text.replace("# pair_exchanges = binance", "pair_exchanges = binance, binance")
    text = text.replace("# pair_providers = default", "pair_providers = default, deepseek")
    trading.write_text(text, encoding="utf-8")
    with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "k", "GOOGLE_STUDIO_API_KEY": "k"}, clear=True):
        return Config(config_paths=[config_dir / name for name in loader.CONFIG_FILES])


async def test_two_markets_on_one_exchange_get_separate_state(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = two_market_config(tmp_path)
    root = object.__new__(CompositionRoot)
    root.logger = MagicMock()
    root.config = config
    monkeypatch.setattr(provisioners.chromadb, "PersistentClient", MagicMock())
    vector = MagicMock()
    vector.prune_aged_documents.return_value = {}
    monkeypatch.setattr(provisioners, "VectorMemoryService", MagicMock(return_value=vector))
    monkeypatch.setattr(root, "_provision_analyzer_layer", AsyncMock(return_value={"engine": MagicMock()}), raising=False)
    shared = {"cost_storage": CostStorage(file_path=str(tmp_path / "costs.json"))}
    monkeypatch.setattr(provisioners, "DeepSeekClient", MagicMock())
    monkeypatch.setattr(provisioners, "GoogleAIClient", MagicMock())
    reg = MarketRegistry(tmp_path / "data", config.MARKET_TYPE, config.EXCHANGE_SANDBOX)
    eth_spec = MarketSpec("ETH/USDC", "1h", "binance", "deepseek")
    reg.record_active([config.MARKETS[0], eth_spec])
    seed = PersistenceManager(root.logger, data_dir=str(reg.market_dir(reg.market_id(config.MARKETS[0])) / "trading"))
    seed.save_trade_decision(TradeDecision(
        timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc), symbol="BTC/USDC", action="BUY",
        confidence="HIGH", price=100.0, quantity=1.0, quote_amount=100.0,
        execution_quality={"eligible": True, "paper": False},
    ))
    seed.save_trade_decision(TradeDecision(
        timestamp=datetime(2026, 1, 1, 1, tzinfo=timezone.utc), symbol="BTC/USDC", action="CLOSE",
        confidence="HIGH", price=110.0, quantity=1.0, fee=0.0, reasoning="close",
        execution_quality={"eligible": True, "paper": False},
    ))

    markets = []
    for spec in config.MARKETS:
        market_id = reg.market_id(spec)
        markets.append(await root._provision_market(spec, reg.market_dir(market_id), {}, {}, MagicMock(), shared))

    account = markets[0]["trading"]["account"]
    assert account is markets[1]["trading"]["account"]
    assert markets[0]["trading"]["strategy"].account is account
    assert markets[1]["trading"]["strategy"].account is account
    assert markets[0]["trading"]["statistics_service"].account is account
    assert markets[0]["trading"]["statistics_service"].get_current_capital(10000.0) == pytest.approx(10010.0)
    assert markets[1]["trading"]["statistics_service"].get_current_capital(10000.0) == pytest.approx(10010.0)
    report = account.report()
    assert report["account"]["current_capital"] == pytest.approx(10010.0)
    assert report["stats"]["total_trades"] == 1
    assert {row["pair"] for row in report["pairs"]} == {"BTC/USDC", "ETH/USDC"}

    btc, eth = (market["config"] for market in markets)
    assert (btc.CRYPTO_PAIR, btc.TIMEFRAME, btc.PROVIDER) == ("BTC/USDC", "4h", config.DEFAULT_PROVIDER)
    assert (eth.CRYPTO_PAIR, eth.TIMEFRAME, eth.PROVIDER) == ("ETH/USDC", "1h", "deepseek")
    assert btc.DATA_DIR != eth.DATA_DIR
    persistence = [market["trading"]["persistence"].data_dir for market in markets]
    assert persistence[0] != persistence[1]
    assert all(Path(path).parent.parent == tmp_path / "data" / "markets" for path in persistence)
    chroma_paths = [entry.kwargs["path"] for entry in provisioners.chromadb.PersistentClient.call_args_list]
    assert len(set(chroma_paths)) == 2
    managers = [market["models"]["manager"] for market in markets]
    assert managers[0].cost_storage is managers[1].cost_storage
    assert managers[0].provider != managers[1].provider
    assert markets[0]["utils"]["token_counter"] is not markets[1]["utils"]["token_counter"]
    with pytest.raises(RuntimeError, match="not bound"):
        _ = config.CRYPTO_PAIR
    assert json.loads(json.dumps(reg.load())) == reg.load()


def test_two_markets_get_notifier_views_sharing_one_runtime_client_and_channel(tmp_path):
    config = two_market_config(tmp_path)
    view_configs = [config.for_market(spec) for spec in config.MARKETS]
    bot = MagicMock()
    file_handler = MagicMock()
    notifier = DiscordNotifier(
        logger=MagicMock(),
        config=view_configs[0],
        unified_parser=MagicMock(),
        formatter=MagicMock(),
        bot=bot,
        file_handler=file_handler,
    )
    views = [notifier.with_config(cfg) for cfg in view_configs]

    assert views[0]._runtime is views[1]._runtime is notifier._runtime
    assert views[0].bot is views[1].bot is bot
    assert views[0].file_handler is views[1].file_handler is file_handler
    assert views[0].config.MAIN_CHANNEL_ID == views[1].config.MAIN_CHANNEL_ID
    assert [view._market_label() for view in views] == ["BTC/USDC 4h @ binance", "ETH/USDC 1h @ binance"]

def test_a_day_of_btc_4h_and_eth_1h_is_six_plus_twenty_four_closes():
    start_ms = 1_798_934_400_000
    end_ms = start_ms + 24 * 3600 * 1000
    closes: dict[str, set[int]] = {}
    for spec in (BTC, ETH_AUTO):
        cursor = start_ms - 1
        seen: set[int] = set()
        while True:
            cursor = TimeframeValidator.calculate_next_candle_time(cursor, spec.timeframe)
            if cursor >= end_ms:
                break
            seen.add(cursor)
        closes[spec.timeframe] = seen

    assert len(closes["4h"]) == 6
    assert len(closes["1h"]) == 24
    assert closes["4h"] <= closes["1h"]
    assert len(closes["4h"] & closes["1h"]) == 6


def test_scripts_select_one_market_by_id_prefix_or_label(tmp_path):
    reg = registry(tmp_path)
    eth = ETH_AUTO.with_exchange("binance")
    with pytest.raises(LookupError, match="No market"):
        reg.select(None)
    reg.record_active([BTC])
    assert reg.select(None) == reg.market_id(BTC)
    reg.record_active([BTC, eth])
    with pytest.raises(LookupError, match="pass --market"):
        reg.select(None)
    assert reg.select("eth/usdc 1h") == reg.market_id(eth)
    assert reg.select("BTC/USDC 4h@binance") == reg.market_id(BTC)
    assert reg.select(reg.market_id(eth)[:10]) == reg.market_id(eth)
    with pytest.raises(LookupError, match="matches 2"):
        reg.select("")


def test_script_selector_prefers_the_exact_default_label_over_named_prefixes(tmp_path):
    reg = registry(tmp_path)
    classic = MarketSpec("BTC/USDC", "4h", "binance", "default", "classic")
    reg.record_active([BTC, classic])

    assert reg.select("BTC/USDC 4h @ binance") == reg.market_id(BTC)
    assert reg.select("btc/usdc 4h @ binance [classic]") == reg.market_id(classic)
    assert reg.select(reg.market_id(BTC)) == reg.market_id(BTC)
    with pytest.raises(LookupError, match="matches 2"):
        reg.select("BTC/USDC 4h")


def test_market_location_spec_keeps_the_named_profile(tmp_path):
    from scripts.market_paths import MarketPaths

    reg = registry(tmp_path)
    classic = MarketSpec("BTC/USDC", "4h", "binance", "default", "classic")
    reg.record_active([classic])
    location = MarketPaths.locate(reg.market_id(classic), tmp_path / "data")
    assert location.spec == classic

    reg.record_active([BTC])
    location = MarketPaths.locate("BTC/USDC 4h @ binance", tmp_path / "data")
    assert location.spec == BTC


class LoopingBot:
    def __init__(self, label: str, error: Exception | None = None) -> None:
        self.running = False
        self.error = error
        self.config = SimpleNamespace(
            CRYPTO_PAIR=label,
            TIMEFRAME="1h",
            MARKET_TYPE="spot",
            EXCHANGE_SANDBOX=False,
            MARKET=SimpleNamespace(label=lambda: label, market_id=lambda *_: f"id-{label}"),
        )

    async def run(self, _symbol: str, _timeframe: str) -> None:
        self.running = True
        await asyncio.sleep(0)
        if self.error is not None:
            raise self.error
        while self.running:
            await asyncio.sleep(0.01)


def supervising_root(reload_requested: bool = False) -> CompositionRoot:
    root = object.__new__(CompositionRoot)
    root.logger = MagicMock()
    root.shutdown_manager = SimpleNamespace(reload_requested=reload_requested, is_shutting_down=False)
    root._market_tasks = {}
    root._markets_stopped = None
    return root


async def test_a_failing_market_is_reported_at_once_and_fails_the_process_after_the_rest_stop():
    root = supervising_root()
    healthy = LoopingBot("BTC/USDC 4h")
    broken = LoopingBot("ETH/USDC 1h", RuntimeError("outage"))
    task = asyncio.create_task(root._run_markets([healthy, broken]))
    for _ in range(100):
        if root.logger.error.called:
            break
        await asyncio.sleep(0.01)

    assert root.logger.error.called
    assert "ETH/USDC 1h" in root.logger.error.call_args.args
    assert healthy.running and not broken.running and not task.done()
    healthy.running = False
    with pytest.raises(RuntimeError, match="outage"):
        await asyncio.wait_for(task, timeout=5)


async def test_a_single_market_failure_reaches_the_process_exit_path():
    with pytest.raises(RuntimeError, match="outage"):
        await asyncio.wait_for(
            supervising_root()._run_markets([LoopingBot("BTC/USDC 4h", RuntimeError("outage"))]), timeout=5
        )


@pytest.mark.parametrize("earlier_failure", [False, True], ids=["all-healthy", "after-a-failure"])
async def test_an_accepted_reload_stops_every_market(earlier_failure):
    root = supervising_root()
    bots = [LoopingBot("BTC/USDC 4h"), LoopingBot("ETH/USDC 1h")]
    if earlier_failure:
        bots.append(LoopingBot("SOL/USDC 15m", RuntimeError("outage")))
    task = asyncio.create_task(root._run_markets(bots))
    await asyncio.sleep(0.05)
    root.shutdown_manager.reload_requested = True
    bots[0].running = False

    await asyncio.wait_for(task, timeout=5)
    assert not any(bot.running for bot in bots)


async def test_shutdown_stops_every_market():
    root = supervising_root()
    bots = [LoopingBot("BTC/USDC 4h"), LoopingBot("ETH/USDC 1h")]
    task = asyncio.create_task(root._run_markets(bots))
    await asyncio.sleep(0.05)
    root.shutdown_manager.is_shutting_down = True

    await asyncio.wait_for(task, timeout=5)
    assert not any(bot.running for bot in bots)


async def test_shutdown_cancels_a_busy_market_after_the_stop_grace(monkeypatch):
    monkeypatch.setattr("start.MARKET_STOP_GRACE_SECONDS", 0.05)
    root = supervising_root()

    class StubbornBot(LoopingBot):
        cancelled = False

        async def run(self, _symbol: str, _timeframe: str) -> None:
            self.running = True
            try:
                await asyncio.sleep(3600)
            except asyncio.CancelledError:
                self.cancelled = True
                raise

    bot = StubbornBot("BTC/USDC 4h")
    task = asyncio.create_task(root._run_markets([bot]))
    await asyncio.sleep(0.05)
    root.shutdown_manager.is_shutting_down = True

    await asyncio.wait_for(task, timeout=5)
    assert bot.cancelled
    assert root.logger.warning.called


@pytest.mark.parametrize(
    ("market_type", "sandbox", "data_dir", "blocked"),
    [
        ("spot", False, "data", False),
        ("spot", True, "data", True),
        ("futures", False, "data", True),
        ("spot", False, "other-data", True),
    ],
    ids=["same-target", "sandbox-change", "market-type-change", "data-dir-change"],
)
def test_the_desk_guard_compares_the_whole_target_with_open_positions(tmp_path, market_type, sandbox, data_dir, blocked):
    reg = registry(tmp_path)
    eth = ETH_AUTO.with_exchange("binance")
    reg.record_active([BTC, eth])
    open_position(reg, eth)
    candidate = SimpleNamespace(
        ROOT_DATA_DIR=str(tmp_path / data_dir), MARKET_TYPE=market_type, EXCHANGE_SANDBOX=sandbox,
        EXECUTOR_API_ENABLED=False,
        SUPPORTED_EXCHANGES=["binance", "kucoin"],
        MARKETS=(BTC, MarketSpec("ETH/USDC", "1h", "binance", "deepseek")),
    )

    reason = CompositionRoot._market_change_blocker(reg, candidate)

    assert (reason is not None) is blocked
    if blocked:
        assert "ETH/USDC 1h @ binance" in reason


async def test_the_reload_key_checks_the_disk_configuration_before_restarting(tmp_path, monkeypatch):
    reg = registry(tmp_path)
    reg.record_active([BTC])
    open_position(reg, BTC)
    root = supervising_root()
    primary = SimpleNamespace(request_reload=MagicMock(return_value=None))
    candidate = SimpleNamespace(
        ROOT_DATA_DIR=str(tmp_path / "data"), MARKET_TYPE="spot", EXCHANGE_SANDBOX=True, MARKETS=(BTC,),
        EXECUTOR_API_ENABLED=False,
        SUPPORTED_EXCHANGES=["binance", "kucoin"],
    )
    monkeypatch.setattr("start.Config", lambda: candidate)

    await root._reload_from_keyboard(reg, primary)
    primary.request_reload.assert_not_called()
    assert "BTC/USDC 4h @ binance" in root.logger.warning.call_args.args[1]

    candidate.EXCHANGE_SANDBOX = False
    await root._reload_from_keyboard(reg, primary)
    primary.request_reload.assert_called_once_with()


async def test_an_auto_pin_outside_the_supported_exchanges_is_resolved_again(tmp_path):
    reg = registry(tmp_path)
    reg.pin_auto(ETH_AUTO, "binance")
    pinned = ETH_AUTO.with_exchange("binance")
    reg.record_active([pinned])
    open_position(reg, pinned)
    candidate = SimpleNamespace(
        ROOT_DATA_DIR=str(tmp_path / "data"), MARKET_TYPE="spot", EXCHANGE_SANDBOX=False,
        EXECUTOR_API_ENABLED=False,
        MARKETS=(ETH_AUTO,), SUPPORTED_EXCHANGES=["kucoin"],
    )

    assert MarketRegistry(tmp_path / "data", "spot", False, ["kucoin"]).pinned_exchange(ETH_AUTO) is None
    assert "ETH/USDC 1h @ binance" in CompositionRoot._market_change_blocker(reg, candidate)

    (reg.market_dir(reg.market_id(pinned)) / "trading" / "positions.json").write_text("null", encoding="utf-8")
    root = composition_root(tmp_path, (ETH_AUTO,))
    root.config.SUPPORTED_EXCHANGES = ["kucoin"]
    exchanges = MagicMock()
    exchanges.find_symbol_exchange = AsyncMock(return_value=(MagicMock(), "kucoin"))
    _, resolved = await root._resolve_markets(exchanges)
    assert [spec for spec, _ in resolved] == [ETH_AUTO.with_exchange("kucoin")]
