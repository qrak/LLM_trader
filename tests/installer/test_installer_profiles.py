import builtins

import pytest

from installer.__main__ import (
    _args_markets_raw,
    _current_markets_raw,
    _parse_markets,
    _prompt_markets,
    build_parser,
)
from installer.config_ops import write_ini_value
from src.config.markets import MarketTable

RAW_THREE_BTC = {
    "crypto_pairs": "BTC/USDC, BTC/USDC, BTC/USDC",
    "timeframes": "4h, 4h, 4h",
    "pair_exchanges": "binance, binance, binance",
    "pair_providers": "default, default, default",
    "strategy_profiles": "classic, current, minimal",
}


def answers(monkeypatch, values):
    iterator = iter(values)
    monkeypatch.setattr(builtins, "input", lambda prompt="": next(iterator))


def test_prompt_markets_keeps_three_btc_profiles_on_default_answers(tmp_path, monkeypatch, capsys):
    answers(monkeypatch, ["", "", "", "", "", "", "", "", "", "", "", "", "", "", "", "n"])

    specs = _prompt_markets(tmp_path, dict(RAW_THREE_BTC))

    assert [(spec.pair, spec.timeframe, spec.exchange, spec.strategy_profile) for spec in specs] == [
        ("BTC/USDC", "4h", "binance", "classic"),
        ("BTC/USDC", "4h", "binance", "current"),
        ("BTC/USDC", "4h", "binance", "minimal"),
    ]
    assert len({spec.market_id("spot", False) for spec in specs}) == 3
    output = capsys.readouterr().out
    assert "classic" in output and "current" in output and "minimal" in output


def test_prompt_markets_accepts_a_changed_profile_and_new_row_profile(tmp_path, monkeypatch):
    answers(
        monkeypatch,
        [
            "", "", "", "", "default",
            "", "", "", "", "current",
            "", "", "", "", "minimal",
            "y",
            "ETH/USDC", "1h", "binance", "default", "classic",
            "n",
        ],
    )

    specs = _prompt_markets(tmp_path, dict(RAW_THREE_BTC))

    assert [(spec.pair, spec.strategy_profile) for spec in specs] == [
        ("BTC/USDC", "default"),
        ("BTC/USDC", "current"),
        ("BTC/USDC", "minimal"),
        ("ETH/USDC", "classic"),
    ]


def test_prompt_markets_rejects_a_duplicate_profile(tmp_path, monkeypatch):
    answers(
        monkeypatch,
        ["", "", "", "", "default", "", "", "", "", "default", "", "", "", "", "minimal", "n"],
    )
    with pytest.raises(ValueError, match="repeats row 1"):
        _prompt_markets(tmp_path, dict(RAW_THREE_BTC))


def test_configure_roundtrip_writes_and_reads_three_btc_profiles(tmp_path):
    config = tmp_path / "config"
    config.mkdir()
    (config / "trading.ini").write_text(
        "[general]\ntimezone = UTC\n\n[exchanges]\nsupported = binance,kucoin\n", encoding="utf-8"
    )
    specs = MarketTable.parse(RAW_THREE_BTC, ("binance", "kucoin"), ("googleai",))
    for key, value in MarketTable.serialize(specs).items():
        write_ini_value(tmp_path, "trading.ini", "general", key, value, backup=True)

    raw = _current_markets_raw(tmp_path)
    assert raw["strategy_profiles"] == "classic, current, minimal"
    loaded = _parse_markets(tmp_path, raw)
    assert loaded == specs
    assert [spec.market_id("spot", False) for spec in loaded] == [
        spec.market_id("spot", False) for spec in specs
    ]


def test_configure_cli_keeps_strategy_profiles_flag(tmp_path):
    args = build_parser().parse_args(
        [
            "--configure",
            "--yes",
            "--crypto-pairs",
            "BTC/USDC, BTC/USDC, BTC/USDC",
            "--timeframes",
            "4h, 4h, 4h",
            "--pair-exchanges",
            "binance, binance, binance",
            "--strategy-profiles",
            "classic, current, minimal",
        ]
    )

    raw = _args_markets_raw(tmp_path, args)
    specs = _parse_markets(tmp_path, raw)

    assert [spec.strategy_profile for spec in specs] == ["classic", "current", "minimal"]
    assert all(spec.pair == "BTC/USDC" for spec in specs)
