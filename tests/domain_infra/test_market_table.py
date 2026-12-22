import os
from pathlib import Path
from unittest.mock import patch

import pytest

from src.config import loader
from src.config.loader import Config
from src.config.markets import MarketSpec, MarketTable, MarketTableError

PROVIDERS = ("deepseek", "openrouter", "googleai", "custom")
SUPPORTED = ("binance", "kucoin")


def parse(**raw):
    return MarketTable.parse(raw, SUPPORTED, PROVIDERS)


def test_two_lists_pair_by_index_with_auto_and_default():
    specs = parse(crypto_pairs="BTC/USDC, ETH/USDC", timeframes="4h, 1h")
    assert specs == (
        MarketSpec("BTC/USDC", "4h", "auto", "default"),
        MarketSpec("ETH/USDC", "1h", "auto", "default"),
    )


def test_four_lists_allow_the_same_exchange_and_different_providers():
    specs = parse(
        crypto_pairs="btc/usdc,ETH/USDC",
        timeframes="4h,1h",
        pair_exchanges="Binance, binance",
        pair_providers="DeepSeek, openrouter",
    )
    assert [(s.pair, s.exchange, s.provider) for s in specs] == [
        ("BTC/USDC", "binance", "deepseek"),
        ("ETH/USDC", "binance", "openrouter"),
    ]
    assert [MarketTable.analyses_per_day(s) for s in specs] == [6, 24]


@pytest.mark.parametrize(
    ("raw", "field", "row"),
    [
        ({"crypto_pairs": "BTC/USDC,,ETH/USDC", "timeframes": "4h,4h,1h"}, "pair", 2),
        ({"crypto_pairs": "BTC/USDC,ETH/USDC", "timeframes": "4h"}, "timeframes", None),
        ({"crypto_pairs": "BTC/USDC,ETH/USDC", "timeframes": "4h,"}, "timeframe", 2),
        ({"crypto_pairs": "BTC/USDC", "timeframes": "3h"}, "timeframe", 1),
        ({"crypto_pairs": "BTC/USDC", "timeframes": "4h", "pair_exchanges": "bybit"}, "exchange", 1),
        ({"crypto_pairs": "BTC/USDC", "timeframes": "4h", "pair_providers": "nobody"}, "provider", 1),
        ({"crypto_pairs": "BTCUSDC", "timeframes": "4h"}, "pair", 1),
        ({"crypto_pairs": "BTC/USDC", "timeframes": "4h", "pair_exchanges": ""}, "pair_exchanges", None),
        ({"timeframes": "4h"}, "crypto_pairs", None),
        ({"crypto_pairs": "BTC/USDC,BTC/USDC", "timeframes": "4h,4h", "pair_exchanges": "binance,binance"}, "pair", 2),
    ],
)
def test_invalid_tables_name_the_field_and_row(raw, field, row):
    with pytest.raises(MarketTableError) as error:
        parse(**raw)
    assert error.value.field == field
    assert error.value.row == row


def test_the_same_pair_on_two_timeframes_or_exchanges_is_allowed():
    specs = parse(
        crypto_pairs="BTC/USDC,BTC/USDC,BTC/USDC",
        timeframes="1h,4h,4h",
        pair_exchanges="binance,binance,kucoin",
    )
    assert len({s.market_id("spot", False) for s in specs}) == 3


def test_market_id_ignores_provider_and_row_order_but_not_identity():
    a = MarketSpec("BTC/USDC", "4h", "binance", "deepseek")
    b = MarketSpec("BTC/USDC", "4h", "binance", "openrouter")
    assert a.market_id("spot", False) == b.market_id("spot", False)
    assert len(a.market_id("spot", False)) == 64
    assert a.market_id("spot", False) != a.market_id("spot", True)
    with pytest.raises(MarketTableError):
        MarketSpec("BTC/USDC", "4h", "auto", "default").market_id("spot", False)


def test_serialize_round_trips():
    specs = parse(crypto_pairs="BTC/USDC,ETH/USDC", timeframes="4h,1h", pair_providers="default,deepseek")
    assert parse(**MarketTable.serialize(specs)) == specs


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


def write_config(tmp_path: Path, *, pairs="BTC/USDC", frames="4h", extra="", sl="15m", executor="false") -> Path:
    path = tmp_path / "trading.ini"
    text = TRADING.format(pairs=pairs, frames=frames, extra=extra, sl=sl, executor=executor)
    path.write_text(text, encoding="utf-8")
    return path


def load(path: Path, env=None) -> Config:
    with patch.dict(os.environ, env or {}, clear=True), patch.object(loader, "KEYS_ENV_PATH", path.parent / "keys.env"):
        return Config(config_paths=[path])


def test_a_single_market_config_reads_like_before(tmp_path):
    config = load(write_config(tmp_path))
    assert (config.CRYPTO_PAIR, config.TIMEFRAME, config.PROVIDER, config.QUOTE_CURRENCY) == (
        "BTC/USDC", "4h", "googleai", "USDC",
    )


def test_an_unbound_multi_market_config_refuses_to_guess_a_market(tmp_path):
    config = load(
        write_config(tmp_path, pairs="BTC/USDC,ETH/USDT", frames="4h,1h", extra="pair_providers = default,deepseek"),
        {"DEEPSEEK_API_KEY": "x"},
    )
    with pytest.raises(RuntimeError, match="not bound"):
        _ = config.CRYPTO_PAIR
    eth = config.for_market(config.MARKETS[1], data_dir=str(tmp_path / "eth"))
    assert (eth.CRYPTO_PAIR, eth.TIMEFRAME_MINUTES, eth.PROVIDER, eth.QUOTE_CURRENCY) == (
        "ETH/USDT", 60, "deepseek", "USDT",
    )
    assert eth.DATA_DIR == str(tmp_path / "eth")
    assert eth.ROOT_DATA_DIR == config.DATA_DIR == "data"
    assert config.USED_PROVIDERS == ("deepseek", "googleai")


def test_a_used_provider_without_its_key_fails_but_an_unused_one_does_not(tmp_path):
    path = write_config(tmp_path, pairs="BTC/USDC,ETH/USDC", frames="4h,1h", extra="pair_providers = default,deepseek")
    with pytest.raises(RuntimeError, match="DEEPSEEK_API_KEY"):
        load(path)
    load(write_config(tmp_path, pairs="BTC/USDC", frames="4h"))


def test_custom_without_url_fails_only_when_a_row_uses_it(tmp_path):
    path = write_config(tmp_path, pairs="BTC/USDC", frames="4h", extra="pair_providers = custom")
    with pytest.raises(RuntimeError, match="custom_base_url"):
        load(path)


def test_every_timeframe_is_checked_against_the_exit_interval(tmp_path):
    with pytest.raises(ValueError, match="row 2"):
        load(write_config(tmp_path, pairs="BTC/USDC,ETH/USDC", frames="4h,5m", sl="15m"))


def test_several_markets_with_the_executor_enabled_refuse_to_load(tmp_path):
    with pytest.raises(RuntimeError, match="paper mode only"):
        load(write_config(tmp_path, pairs="BTC/USDC,ETH/USDC", frames="4h,1h", executor="true"))
    assert load(write_config(tmp_path, executor="true")).EXECUTOR_API_ENABLED is True


def test_an_explicit_intent_journal_is_refused_when_several_markets_share_it(tmp_path):
    single = write_config(tmp_path)
    single.write_text(
        single.read_text(encoding="utf-8").replace(
            "enabled = false", "enabled = false\nintent_journal_path = data/trading/intents.jsonl"
        ),
        encoding="utf-8",
    )
    assert load(single).BOT_INTENT_JOURNAL_PATH == "data/trading/intents.jsonl"

    several = write_config(tmp_path, pairs="BTC/USDC,BTC/USDC", frames="4h,1h")
    several.write_text(
        several.read_text(encoding="utf-8").replace(
            "enabled = false", "enabled = false\nintent_journal_path = data/trading/intents.jsonl"
        ),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="intent_journal_path"):
        load(several)


def test_several_markets_keep_separate_intent_journals_by_default(tmp_path):
    config = load(write_config(tmp_path, pairs="BTC/USDC,BTC/USDC", frames="4h,1h"))
    journals = {
        config.for_market(spec, data_dir=str(tmp_path / spec.timeframe)).BOT_INTENT_JOURNAL_PATH
        for spec in config.MARKETS
    }
    assert len(journals) == 2
