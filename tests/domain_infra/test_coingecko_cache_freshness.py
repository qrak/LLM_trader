
import asyncio
import json
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from aiohttp_client_cache.session import CachedSession

from src.analyzer.formatters.market_overview_formatter import MarketOverviewFormatter
from src.platforms.coingecko import CoinGeckoAPI
from tests.conftest import null_logger

_SOURCE_EPOCH = 1757191107
_STALE_SOURCE_TS = "2025-09-06T20:38:27+00:00"
_TOTAL_MARKET_CAP = 3879827856621.05


def make_client(tmp_path, logger=None) -> CoinGeckoAPI:
    return CoinGeckoAPI(
        logger=logger or null_logger(),
        cache_backend=None,
        cache_dir=str(tmp_path),
        update_interval_hours=24,
        global_api_url="https://api.coingecko.com/api/v3/global",
        api_base_url="https://api.coingecko.com/api/v3",
    )


def global_payload(updated_at: object = _SOURCE_EPOCH) -> dict:
    data: dict = {
        "total_market_cap": {"usd": _TOTAL_MARKET_CAP},
        "market_cap_change_percentage_24h_usd": -1.29,
        "total_volume": {"usd": 1000.0},
        "market_cap_percentage": {"btc": 56.52, "eth": 13.27},
        "active_cryptocurrencies": 14078,
        "markets": 1200,
    }
    if updated_at is not None:
        data["updated_at"] = updated_at
    return {"data": data}


def test_processed_global_data_carries_the_source_updated_at(tmp_path):
    client = make_client(tmp_path)

    processed = client._process_global_data(global_payload())

    assert processed["source_updated_at"] == _STALE_SOURCE_TS
    assert processed["market_cap"]["total_usd"] == _TOTAL_MARKET_CAP
    assert processed["dominance"] == {"btc": 56.52, "eth": 13.27}


def test_coin_name_prefers_the_canonical_id_over_same_symbol_noise(tmp_path):
    client = make_client(tmp_path)
    client._update_symbol_map([
        {"id": "batcat", "symbol": "btc", "name": "batcat"},
        {"id": "bitcoin", "symbol": "btc", "name": "Bitcoin"},
    ])

    assert client.coin_name("BTC") == "Bitcoin"


def test_coin_name_refuses_an_ambiguous_symbol_without_a_canonical_id(tmp_path):
    client = make_client(tmp_path)
    client._update_symbol_map([
        {"id": "ai-community", "symbol": "ai", "name": "AI Community"},
        {"id": "ai-pin", "symbol": "ai", "name": "AI PIN"},
    ])

    assert client.coin_name("AI") is None


def test_coin_name_accepts_a_single_candidate(tmp_path):
    client = make_client(tmp_path)
    client._update_symbol_map([{"id": "obscure-coin", "symbol": "obsc", "name": "Obscure Coin"}])

    assert client.coin_name("OBSC") == "Obscure Coin"


def test_coin_name_is_none_for_an_unknown_symbol(tmp_path):
    client = make_client(tmp_path)
    client._update_symbol_map([{"id": "bitcoin", "symbol": "btc", "name": "Bitcoin"}])

    assert client.coin_name("NOPE") is None


def test_processed_global_data_omits_the_source_timestamp_when_it_is_absent(tmp_path):
    logger = null_logger()
    client = make_client(tmp_path, logger)

    processed = client._process_global_data(global_payload(updated_at=None))

    assert "source_updated_at" not in processed
    logger.warning.assert_not_called()


def test_processed_global_data_reports_an_unusable_updated_at(tmp_path):
    logger = null_logger()
    client = make_client(tmp_path, logger)

    processed = client._process_global_data(global_payload(updated_at="not-an-epoch"))

    assert "source_updated_at" not in processed
    logger.warning.assert_called_once_with("Unusable CoinGecko updated_at value: %r", "not-an-epoch")


def test_stale_source_data_is_reported(tmp_path):
    logger = null_logger()
    client = make_client(tmp_path, logger)

    client._warn_if_source_data_is_stale({"source_updated_at": _STALE_SOURCE_TS})

    assert logger.warning.call_count == 1
    assert "h old according to the API" in logger.warning.call_args.args[0]


@pytest.mark.parametrize(
    "processed_global",
    [
        {"source_updated_at": (datetime.now(UTC) - timedelta(hours=2)).isoformat()},
        {"source_updated_at": "not-a-timestamp"},
        {},
    ],
    ids=["fresh", "unparsable", "missing"],
)
def test_source_data_within_the_threshold_stays_silent(tmp_path, processed_global):
    logger = null_logger()
    client = make_client(tmp_path, logger)

    client._warn_if_source_data_is_stale(processed_global)

    logger.warning.assert_not_called()


def test_entry_without_an_expiry_is_reported_once_per_endpoint(tmp_path):
    logger = null_logger()
    client = make_client(tmp_path, logger)
    response = SimpleNamespace(expires=None, created_at="2025-11-07T15:16:37+00:00", from_cache=True)

    client._warn_if_response_has_no_expiry(response, "coins/list")
    client._warn_if_response_has_no_expiry(response, "coins/list")

    assert logger.warning.call_count == 1
    assert logger.warning.call_args.args[1] == "coins/list"


def test_entry_with_an_expiry_stays_silent(tmp_path):
    logger = null_logger()
    client = make_client(tmp_path, logger)
    response = SimpleNamespace(expires=datetime.now(UTC), from_cache=True)

    client._warn_if_response_has_no_expiry(response, "coins/list")

    logger.warning.assert_not_called()


def test_response_fresh_from_the_network_stays_silent(tmp_path):

    logger = null_logger()
    client = make_client(tmp_path, logger)
    response = SimpleNamespace(expires=None, created_at=None, from_cache=False)

    client._warn_if_response_has_no_expiry(response, "coins/list")

    logger.warning.assert_not_called()


def test_market_overview_block_shows_the_source_timestamp(format_utils):
    formatter = MarketOverviewFormatter(logger=null_logger(), format_utils=format_utils)

    text = formatter.format_market_overview(
        {"source_updated_at": _STALE_SOURCE_TS,
         "market_cap": {"total_usd": _TOTAL_MARKET_CAP, "change_24h": -3.2},
         "volume": {"total_usd": 100}}
    )

    assert f"- Market data source updated: {_STALE_SOURCE_TS} (" in text
    assert re.search(r"Market data source updated: \S+ \(\d+\.\d h old\)", text)
    assert "- Total Market Cap: $" in text
    assert "Total Market Cap Change (24h at source snapshot, DOWN): -3.20%" in text
    assert "Total Market Volume (24h at source snapshot): $100.00" in text


def test_market_overview_block_omits_the_source_timestamp_when_absent(format_utils):
    formatter = MarketOverviewFormatter(logger=null_logger(), format_utils=format_utils)

    text = formatter.format_market_overview({"market_cap": {"total_usd": _TOTAL_MARKET_CAP}})

    assert "Market data source updated" not in text


def test_market_overview_block_marks_a_stale_source(format_utils):
    formatter = MarketOverviewFormatter(logger=null_logger(), format_utils=format_utils)

    text = formatter.format_market_overview({"source_updated_at": _STALE_SOURCE_TS})

    assert "h old) — STALE, treat as historical, not current" in text


def test_market_overview_block_keeps_a_fresh_source_unmarked(format_utils):
    formatter = MarketOverviewFormatter(logger=null_logger(), format_utils=format_utils)
    fresh_ts = (datetime.now(UTC) - timedelta(hours=2)).isoformat()

    text = formatter.format_market_overview({"source_updated_at": fresh_ts})

    assert "h old)" in text
    assert "STALE" not in text


def write_cache(client: CoinGeckoAPI, hours_old: float) -> None:
    source_ts = (datetime.now(UTC) - timedelta(hours=hours_old)).isoformat()
    payload = {
        "timestamp": source_ts,
        "data": {"source_updated_at": source_ts, "market_cap": {"total_usd": _TOTAL_MARKET_CAP}},
    }
    with open(client.coingecko_cache_file, "w", encoding="utf-8") as f:
        json.dump(payload, f)


class _Response:
    def __init__(self, payload):
        self.status = 200
        self._payload = payload

    async def json(self):
        return self._payload


class _Context:
    def __init__(self, payload):
        self._payload = payload

    async def __aenter__(self):
        return _Response(self._payload)

    async def __aexit__(self, *args):
        return False


class FakeSession:
    def __init__(self, global_data: dict, coins_markets_url: str, global_defi_url: str):
        self.global_data = global_data
        self.coins_markets_url = coins_markets_url
        self.global_defi_url = global_defi_url
        self.calls: list[tuple[str, dict]] = []

    def get(self, url: str, **kwargs):
        self.calls.append((url, kwargs))
        if url == self.coins_markets_url:
            return _Context([])
        if url == self.global_defi_url:
            return _Context({"data": {}})
        return _Context(self.global_data)


async def test_cached_snapshot_within_the_source_cap_is_served_without_a_fetch(tmp_path):
    client = make_client(tmp_path)
    write_cache(client, 2)
    client.last_update = datetime.now(UTC) - timedelta(hours=2)
    session = FakeSession(global_payload(), client.coins_markets_url, client.global_defi_url)
    client.session = cast(CachedSession, session)

    data = await client.get_global_market_data()

    assert session.calls == []
    assert data["market_cap"]["total_usd"] == _TOTAL_MARKET_CAP


async def test_cached_snapshot_past_the_source_cap_is_refetched(tmp_path):
    client = make_client(tmp_path)
    write_cache(client, 20)
    client.last_update = datetime.now(UTC) - timedelta(hours=20)
    fresh_epoch = int((datetime.now(UTC) - timedelta(minutes=5)).timestamp())
    session = FakeSession(global_payload(updated_at=fresh_epoch), client.coins_markets_url, client.global_defi_url)
    client.session = cast(CachedSession, session)

    data = await client.get_global_market_data()

    assert {kwargs["expire_after"] for _, kwargs in session.calls} == {0}
    assert len(session.calls) == 3
    assert data["market_cap"]["total_usd"] == _TOTAL_MARKET_CAP
    content = await asyncio.to_thread(Path(client.coingecko_cache_file).read_text, encoding="utf-8")
    assert client._source_age_hours(json.loads(content)) < 1


async def test_outage_fallback_past_the_source_cap_reports_its_age(tmp_path):
    logger = null_logger()
    client = make_client(tmp_path, logger)
    write_cache(client, 20)
    client.last_update = datetime.now(UTC) - timedelta(hours=20)
    client.session = cast(CachedSession, FakeSession({}, client.coins_markets_url, client.global_defi_url))

    data = await client.get_global_market_data()

    assert data["market_cap"]["total_usd"] == _TOTAL_MARKET_CAP
    assert "as an outage fallback" in logger.warning.call_args.args[0]
