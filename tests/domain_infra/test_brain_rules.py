from __future__ import annotations

from scripts import brain_rules, market_paths
from src.config.markets import MarketSpec
from src.utils.market_registry import MarketRegistry


def seed_two_brains(tmp_path):
    root = tmp_path / "data"
    registry = MarketRegistry(root, "spot", False)
    specs = (
        MarketSpec("BTC/USDC", "4h", "binance", "default"),
        MarketSpec("ETH/USDC", "1h", "binance", "default"),
    )
    registry.record_active(list(specs))
    directories = {}
    for spec in specs:
        store = registry.market_dir(registry.market_id(spec)) / "trading" / (
            f"brain_{spec.pair.replace('/', '_')}_{spec.timeframe}"
        )
        store.mkdir(parents=True)
        directories[spec.pair] = store
    return root, directories


def test_brain_rules_resolve_the_selected_market_brain(tmp_path, monkeypatch, capsys):
    root, directories = seed_two_brains(tmp_path)
    monkeypatch.setattr(market_paths, "DATA_ROOT", root)
    opened = []

    class FakeStore:
        def __init__(self, brain_dir, timeframe_minutes, logger=None):
            opened.append((brain_dir, timeframe_minutes))
            self.brain_dir = brain_dir

        def rules(self):
            return []

    monkeypatch.setattr(brain_rules, "BrainRuleStore", FakeStore)

    assert brain_rules.main(["list"]) == 2

    captured = capsys.readouterr()
    assert captured.out == ""
    assert "--market" in captured.err
    assert "BTC/USDC 4h" in captured.err and "ETH/USDC 1h" in captured.err

    assert brain_rules.main(["list", "--market", "eth/usdc 1h"]) == 0

    assert opened == [(directories["ETH/USDC"], 60)]
