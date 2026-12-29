import hashlib
import json
import os
from unittest.mock import patch

import pytest

from src.config import loader
from src.config.loader import Config
from src.config.markets import (
    DEFAULT_STRATEGY_PROFILE,
    PAPER_ONLY_STRATEGY_PROFILES,
    STRATEGY_PROFILES,
    MarketSpec,
    MarketTable,
    MarketTableError,
)
from src.config.settings_editor import SettingsEditor, SettingsError
from src.logger.market_log_context import MarketLogContext
from src.utils.market_registry import MarketRegistry

PROVIDERS = ("deepseek", "openrouter", "googleai", "custom")
SUPPORTED = ("binance", "kucoin")


def parse(**raw):
    return MarketTable.parse(raw, SUPPORTED, PROVIDERS)


def legacy_market_id(spec, market_type="spot", sandbox=False):
    material = [spec.exchange, spec.pair, spec.timeframe, market_type, bool(sandbox)]
    encoded = json.dumps(material, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def test_default_profile_keeps_the_old_id_and_label():
    spec = parse(crypto_pairs="BTC/USDC", timeframes="4h", pair_exchanges="binance")
    assert spec[0].strategy_profile == DEFAULT_STRATEGY_PROFILE
    assert spec[0].market_id("spot", False) == legacy_market_id(spec[0])
    assert spec[0].label() == "BTC/USDC 4h @ binance"


def test_named_profiles_get_new_ids_labels_and_are_paper_only():
    specs = parse(
        crypto_pairs="BTC/USDC,BTC/USDC,BTC/USDC,BTC/USDC,BTC/USDC",
        timeframes="4h,4h,4h,4h,4h",
        pair_exchanges="binance,binance,binance,binance,binance",
        strategy_profiles="default,classic,current,current+,minimal",
    )
    assert [spec.strategy_profile for spec in specs] == list(STRATEGY_PROFILES)
    ids = [spec.market_id("spot", False) for spec in specs]
    assert len(set(ids)) == len(STRATEGY_PROFILES)
    assert ids[0] == legacy_market_id(specs[0])
    for spec in specs[1:]:
        material = [spec.exchange, spec.pair, spec.timeframe, "spot", False, spec.strategy_profile]
        encoded = json.dumps(material, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        assert spec.market_id("spot", False) == hashlib.sha256(encoded).hexdigest()
        assert spec.label() == f"BTC/USDC 4h @ binance [{spec.strategy_profile}]"
        assert spec.is_paper_only
    assert not specs[0].is_paper_only
    assert {spec.strategy_profile for spec in specs if spec.is_paper_only} == set(PAPER_ONLY_STRATEGY_PROFILES)


def test_duplicate_profile_rows_are_rejected_but_different_profiles_are_allowed():
    specs = parse(
        crypto_pairs="BTC/USDC,BTC/USDC",
        timeframes="4h,4h",
        pair_exchanges="binance,binance",
        strategy_profiles="classic,current",
    )
    assert len({spec.market_id("spot", False) for spec in specs}) == 2
    with pytest.raises(MarketTableError) as error:
        parse(
            crypto_pairs="BTC/USDC,BTC/USDC",
            timeframes="4h,4h",
            pair_exchanges="binance,binance",
            strategy_profiles="classic,classic",
        )
    assert error.value.field == "pair"
    assert error.value.row == 2


@pytest.mark.parametrize(
    ("raw", "field", "row"),
    [
        ({"crypto_pairs": "BTC/USDC", "timeframes": "4h", "strategy_profiles": "nope"}, "strategy_profile", 1),
        ({"crypto_pairs": "BTC/USDC", "timeframes": "4h", "strategy_profiles": ""}, "strategy_profiles", None),
        (
            {"crypto_pairs": "BTC/USDC,ETH/USDC", "timeframes": "4h,1h", "strategy_profiles": "default"},
            "strategy_profiles",
            None,
        ),
    ],
)
def test_invalid_strategy_profile_tables_name_field_and_row(raw, field, row):
    with pytest.raises(MarketTableError) as error:
        parse(**raw)
    assert error.value.field == field
    assert error.value.row == row


def test_serialize_round_trips_and_always_writes_the_profile_column():
    named = parse(
        crypto_pairs="BTC/USDC,ETH/USDC",
        timeframes="4h,1h",
        pair_providers="default,deepseek",
        strategy_profiles="Classic,current",
    )
    serialized = MarketTable.serialize(named)
    assert serialized["strategy_profiles"] == "classic, current"
    assert parse(**serialized) == named
    defaults = parse(crypto_pairs="BTC/USDC", timeframes="4h")
    assert MarketTable.serialize(defaults)["strategy_profiles"] == "default"
    assert parse(**MarketTable.serialize(defaults)) == defaults


TRADING = """[general]
crypto_pairs = {pairs}
timeframes = {frames}
{extra}
candle_limit = 999
ai_chart_candle_limit = 125
market_type = spot

[risk_management]
stop_loss_check_interval = {sl}
take_profit_check_interval = {sl}

[exchanges]
supported = binance,kucoin

[executor_api]
enabled = {executor}

[ai_providers]
provider = googleai

[model_config]
max_tokens = 1000
google_max_tokens = 1000
"""


def write_config(tmp_path, *, pairs="BTC/USDC", frames="4h", extra="", sl="15m", executor="false"):
    path = tmp_path / "trading.ini"
    path.write_text(
        TRADING.format(pairs=pairs, frames=frames, extra=extra, sl=sl, executor=executor), encoding="utf-8"
    )
    return path


def load(path, env=None):
    with patch.dict(os.environ, env or {}, clear=True), patch.object(loader, "KEYS_ENV_PATH", path.parent / "keys.env"):
        return Config(config_paths=[path])


def test_named_profile_config_is_paper_only_and_exposes_the_profile(tmp_path):
    config = load(
        write_config(
            tmp_path,
            pairs="BTC/USDC,BTC/USDC",
            frames="4h,4h",
            extra="pair_exchanges = binance, binance\nstrategy_profiles = classic, default",
        )
    )
    classic = config.for_market(config.MARKETS[0])
    plain = config.for_market(config.MARKETS[1])
    assert classic.STRATEGY_PROFILE == "classic"
    assert plain.STRATEGY_PROFILE == "default"
    with pytest.raises(RuntimeError, match="not bound"):
        _ = config.STRATEGY_PROFILE
    with pytest.raises(RuntimeError, match="paper mode only"):
        load(write_config(tmp_path, extra="pair_exchanges = binance\nstrategy_profiles = classic", executor="true"))
    with pytest.raises(RuntimeError, match="paper mode only"):
        load(
            write_config(
                tmp_path,
                pairs="BTC/USDC,ETH/USDC",
                frames="4h,1h",
                extra="pair_exchanges = binance, binance\nstrategy_profiles = default, minimal",
                executor="true",
            )
        )
    assert load(write_config(tmp_path, executor="true")).STRATEGY_PROFILE == "default"


def test_registry_keeps_named_labels_and_old_entries_default(tmp_path):
    reg = MarketRegistry(tmp_path / "data", "spot", False)
    plain = MarketSpec("BTC/USDC", "4h", "binance", "default")
    classic = MarketSpec("BTC/USDC", "4h", "binance", "default", "classic")
    reg.record_active([plain, classic])
    known = reg.known_markets()
    assert known[reg.market_id(plain)]["strategy_profile"] == "default"
    assert known[reg.market_id(classic)]["strategy_profile"] == "classic"
    legacy_id = legacy_market_id(plain)
    assert reg.market_id(plain) == legacy_id
    assert reg.market_dir(legacy_id) != reg.market_dir(reg.market_id(classic))
    old_entry = {"legacy": {"pair": "ETH/USDC", "timeframe": "1h", "exchange": "binance"}}
    assert reg._label("legacy", old_entry) == "ETH/USDC 1h @ binance"
    classic_dir = reg.market_dir(reg.market_id(classic)) / "trading"
    classic_dir.mkdir(parents=True)
    (classic_dir / "positions.json").write_text('{"symbol": "BTC/USDC"}', encoding="utf-8")
    assert reg.removal_blockers([plain]) == ["BTC/USDC 4h @ binance [classic]"]
    assert reg.removal_blockers([plain, classic]) == []
    assert reg.select(reg.market_id(classic)[:12]) == reg.market_id(classic)


def test_market_log_context_adds_profile_only_for_named(tmp_path):
    config = load(
        write_config(
            tmp_path,
            pairs="BTC/USDC,BTC/USDC",
            frames="4h,4h",
            extra="pair_exchanges = binance, binance\nstrategy_profiles = classic, default",
        )
    )
    classic = MarketLogContext.identity(config.for_market(config.MARKETS[0]))
    plain = MarketLogContext.identity(config.for_market(config.MARKETS[1]))
    assert classic.label == "BTC/USDC 4h [classic]"
    assert plain.label == "BTC/USDC 4h"


def test_settings_editor_exposes_profiles_and_blocks_named_with_executor(tmp_path):
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    for name in loader.CONFIG_FILES:
        source = loader.CONFIG_DIR / f"{name}.example"
        (config_dir / name).write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    editor = SettingsEditor(
        config_paths=[config_dir / name for name in loader.CONFIG_FILES],
        keys_path=tmp_path / "keys.env",
        keys_example_path=tmp_path / "keys.env.example",
    )
    before = editor.read_config()
    assert before["market_options"]["strategy_profiles"] == list(STRATEGY_PROFILES)
    assert before["markets"][0]["strategy_profile"] == "default"
    with pytest.raises(SettingsError) as error:
        editor.update_config(
            before["etag"],
            [{"section": "executor_api", "key": "enabled", "value": "true"}],
            markets=[{**before["markets"][0], "strategy_profile": "classic"}],
        )
    assert (error.value.status, error.value.field, error.value.row) == (422, "strategy_profile", 1)
    assert "paper" in str(error.value)
    saved = editor.update_config(
        before["etag"],
        [],
        markets=[{**before["markets"][0], "strategy_profile": "classic"}],
    )
    assert saved["markets"][0]["strategy_profile"] == "classic"
    trading = (config_dir / "trading.ini").read_text(encoding="utf-8")
    assert "strategy_profiles = classic" in trading
    after = editor.read_config()
    saved_back = editor.update_config(
        after["etag"],
        [],
        markets=[{**after["markets"][0], "strategy_profile": "default"}],
    )
    assert saved_back["markets"][0]["strategy_profile"] == "default"
    trading = (config_dir / "trading.ini").read_text(encoding="utf-8")
    assert "strategy_profiles = default" in trading
    assert "classic" not in trading.split("[general]")[1].split("[")[0]


def test_notifier_market_label_adds_profile_only_for_named():
    from types import SimpleNamespace

    from src.notifiers.notifier import DiscordNotifier

    classic = object.__new__(DiscordNotifier)
    classic.config = SimpleNamespace(MARKET=MarketSpec("BTC/USDC", "4h", "binance", "default", "classic"))
    assert classic._market_label() == "BTC/USDC 4h @ binance [classic]"
    assert classic._market_label("ETH/USDT", "1h") == "ETH/USDT 1h @ binance [classic]"
    plain = object.__new__(DiscordNotifier)
    plain.config = SimpleNamespace(MARKET=MarketSpec("BTC/USDC", "4h", "binance", "default"))
    assert plain._market_label() == "BTC/USDC 4h @ binance"
    assert plain._market_label("ETH/USDT", "1h") == "ETH/USDT 1h @ binance"
