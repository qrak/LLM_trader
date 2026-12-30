

import asyncio
import json
import time
from datetime import UTC, datetime, timedelta
from unittest.mock import call

import pytest

from src.analyzer.formatters.market_overview_formatter import MarketOverviewFormatter
from src.platforms.defillama import DefiLlamaClient
from src.rag.market_components.market_data_fetcher import MarketDataFetcher
from src.utils.format_utils import FormatUtils
from tests.conftest import null_logger

CHAINS_URL = "https://api.llama.fi/v2/chains"
STABLECOINS_URL = "https://stablecoins.llama.fi/stablecoins"
DEX_URL = "https://api.llama.fi/overview/dexs"
FEES_URL = "https://api.llama.fi/overview/fees"
OPTIONS_URL = "https://api.llama.fi/overview/options"

CHAINS_BODY = json.dumps([
    {"gecko_id": "ethereum", "tvl": 60.0, "tokenSymbol": "ETH", "cmcId": "1027",
     "name": "Ethereum", "chainId": 1},
    {"gecko_id": "solana", "tvl": 40.0, "tokenSymbol": "SOL", "cmcId": "5426",
     "name": "Solana", "chainId": 101},
])
STABLECOINS_BODY = json.dumps({"peggedAssets": [{
    "id": "1", "name": "Tether", "symbol": "USDT", "gecko_id": "tether",
    "pegType": "peggedUSD", "circulating": {"peggedUSD": 1000.0},
    "circulatingPrevDay": {"peggedUSD": 900.0},
}]})
EMPTY_OVERVIEW_BODY = json.dumps({"protocols": [], "total24h": 1.0})


class FakeResponse:
    def __init__(self, status, body, content_type="application/json"):
        self.status = status
        self._body = body.encode("utf-8") if isinstance(body, str) else body
        self.headers = {"Content-Type": content_type}

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        return False

    async def read(self):
        return self._body


class FakeSession:
    def __init__(self, routes):
        self.routes = routes
        self.requested = []

    def get(self, url):
        self.requested.append(url)
        return self.routes[url]


def make_client(tmp_path, routes, logger=None, **kwargs):

    return DefiLlamaClient(
        logger or null_logger(),
        session=FakeSession(routes),
        cache_dir=str(tmp_path),
        update_interval_hours=kwargs.pop("update_interval_hours", 0.25),
        fetch_timeout_seconds=kwargs.pop("fetch_timeout_seconds", 30.0),
        max_stale_hours=kwargs.pop("max_stale_hours", 6.0),
        base_url="https://api.llama.fi",
        stablecoins_url="https://stablecoins.llama.fi",
        **kwargs,
    )


async def test_chain_tvl_is_read_from_a_text_html_json_body(tmp_path):
    logger = null_logger()
    client = make_client(
        tmp_path, {CHAINS_URL: FakeResponse(200, CHAINS_BODY, "text/html; charset=utf-8")}, logger
    )

    chains = await client.get_chains_tvl()

    assert [chain.name for chain in chains] == ["Ethereum", "Solana"]
    assert [chain.tvl for chain in chains] == [60.0, 40.0]
    assert not logger.error.called


async def test_macro_overview_survives_the_mislabeled_chain_endpoint(tmp_path):
    logger = null_logger()
    client = make_client(tmp_path, {
        STABLECOINS_URL: FakeResponse(200, STABLECOINS_BODY),
        CHAINS_URL: FakeResponse(200, CHAINS_BODY, "text/html; charset=utf-8"),
    }, logger)

    macro = await client.get_macro_overview()

    assert macro is not None
    assert macro.total_tvl == 100.0
    assert macro.stablecoins_market_cap == 1000.0
    assert macro.stablecoins_24h_change == pytest.approx(11.111111, rel=1e-5)
    assert [chain.name for chain in macro.top_chains] == ["Ethereum", "Solana"]
    assert not logger.error.called
    assert not logger.warning.called


async def test_defi_fundamentals_complete_instead_of_logging_a_bare_none(tmp_path):
    logger = null_logger()
    client = make_client(tmp_path, {
        STABLECOINS_URL: FakeResponse(200, STABLECOINS_BODY),
        CHAINS_URL: FakeResponse(200, CHAINS_BODY, "text/html; charset=utf-8"),
        DEX_URL: FakeResponse(200, EMPTY_OVERVIEW_BODY),
        FEES_URL: FakeResponse(200, EMPTY_OVERVIEW_BODY),
        OPTIONS_URL: FakeResponse(200, EMPTY_OVERVIEW_BODY),
    }, logger)

    fundamentals = await client.get_defi_fundamentals()

    assert fundamentals is not None
    assert fundamentals.macro.total_tvl == 100.0
    assert fundamentals.dex_volumes is not None
    assert not logger.error.called


async def test_an_html_body_is_named_instead_of_raising(tmp_path):
    logger = null_logger()
    client = make_client(
        tmp_path, {CHAINS_URL: FakeResponse(200, "<html>challenge</html>", "text/html")}, logger
    )

    assert await client.get_chains_tvl() == []
    non_json = [
        entry for entry in logger.error.call_args_list
        if entry.args[0] == "DefiLlama %s did not return JSON (%s): %s"
    ]
    assert len(non_json) == 1
    assert non_json[0].args[1] == CHAINS_URL
    assert "<html>challenge</html>" in non_json[0].args[3]


async def test_a_non_200_answer_reports_its_status_and_url(tmp_path):
    logger = null_logger()
    client = make_client(
        tmp_path, {CHAINS_URL: FakeResponse(503, "upstream down", "text/plain")}, logger
    )

    assert await client.get_chains_tvl() == []
    assert call("DefiLlama %s answered HTTP %s", CHAINS_URL, 503) in logger.warning.call_args_list


async def test_a_json_object_where_a_list_belongs_is_named_by_shape(tmp_path):
    logger = null_logger()
    client = make_client(
        tmp_path,
        {CHAINS_URL: FakeResponse(200, json.dumps({"error": "rate limited"}))},
        logger,
    )

    assert await client.get_chains_tvl() == []
    assert call(
        "DefiLlama %s returned %s, expected %s", CHAINS_URL, "dict", "list"
    ) in logger.error.call_args_list


async def test_a_mixed_chain_array_keeps_its_object_members(tmp_path):
    body = json.dumps([{"name": "Ethereum", "tvl": 60.0}, "not-a-chain", 7])
    client = make_client(tmp_path, {CHAINS_URL: FakeResponse(200, body, "text/html")})

    chains = await client.get_chains_tvl()

    assert [chain.name for chain in chains] == ["Ethereum"]


async def test_macro_failure_names_the_empty_source(tmp_path):
    logger = null_logger()
    client = make_client(tmp_path, {
        STABLECOINS_URL: FakeResponse(200, STABLECOINS_BODY),
        CHAINS_URL: FakeResponse(200, "<html>challenge</html>", "text/html"),
    }, logger)

    assert await client.get_macro_overview() is None
    assert call(
        "Macro overview unavailable: stablecoins=%s chains=%s", 1, 0
    ) in logger.warning.call_args_list


async def test_one_fundamentals_snapshot_spends_exactly_five_requests_and_is_then_cached(tmp_path):
    routes = {
        CHAINS_URL: FakeResponse(200, CHAINS_BODY),
        STABLECOINS_URL: FakeResponse(200, STABLECOINS_BODY),
        DEX_URL: FakeResponse(200, EMPTY_OVERVIEW_BODY),
        FEES_URL: FakeResponse(200, EMPTY_OVERVIEW_BODY),
        OPTIONS_URL: FakeResponse(200, EMPTY_OVERVIEW_BODY),
    }
    client = make_client(tmp_path, routes)

    first = await client.get_defi_fundamentals()
    requests_after_first = list(client.session.requested)
    second = await client.get_defi_fundamentals()

    assert first is not None
    assert first.macro is not None
    assert second is not None
    assert second.macro == first.macro
    assert second.dex_volumes == first.dex_volumes
    assert second.stale_components == []
    assert len(requests_after_first) == 5
    assert client.session.requested == requests_after_first
    assert sorted(requests_after_first) == sorted(routes)

class SlowResponse(FakeResponse):
    async def read(self):
        await asyncio.sleep(1)
        return await super().read()


async def test_a_slow_component_is_bounded_without_dropping_fresh_components(tmp_path):
    logger = null_logger()
    client = make_client(tmp_path, {
        CHAINS_URL: FakeResponse(200, CHAINS_BODY),
        STABLECOINS_URL: FakeResponse(200, STABLECOINS_BODY),
        DEX_URL: FakeResponse(200, EMPTY_OVERVIEW_BODY),
        FEES_URL: FakeResponse(200, EMPTY_OVERVIEW_BODY),
        OPTIONS_URL: SlowResponse(200, EMPTY_OVERVIEW_BODY),
    }, logger, fetch_timeout_seconds=0.02)
    started = time.monotonic()

    result = await client.get_defi_fundamentals()

    assert time.monotonic() - started < 0.5
    assert result is not None
    assert result.macro is not None
    assert result.dex_volumes is not None
    assert result.fees is not None
    assert result.options is None
    assert result.stale_components == []
    assert call("DefiLlama %s refresh failed: %s", "options", "timed out after 0.02s") in logger.warning.call_args_list


async def test_failed_components_fall_back_with_age_and_stale_mark(tmp_path):
    routes = {
        CHAINS_URL: FakeResponse(200, CHAINS_BODY),
        STABLECOINS_URL: FakeResponse(200, STABLECOINS_BODY),
        DEX_URL: FakeResponse(200, EMPTY_OVERVIEW_BODY),
        FEES_URL: FakeResponse(200, EMPTY_OVERVIEW_BODY),
        OPTIONS_URL: FakeResponse(200, EMPTY_OVERVIEW_BODY),
    }
    now = [datetime(2026, 12, 28, 0, 0, tzinfo=UTC)]
    client = make_client(tmp_path, routes, clock=lambda: now[0])
    first = await client.get_defi_fundamentals()
    assert first is not None and first.dex_volumes is not None

    routes[DEX_URL] = FakeResponse(524, "timeout")
    routes[FEES_URL] = FakeResponse(524, "timeout")
    routes[OPTIONS_URL] = FakeResponse(524, "timeout")
    now[0] += timedelta(minutes=20)

    second = await client.get_defi_fundamentals()

    assert second is not None
    assert second.dex_volumes is not None
    assert second.dex_volumes.total_24h == 1.0
    assert second.fees == first.fees
    assert second.options == first.options
    assert second.component_age_seconds["macro"] == 0.0
    assert second.component_age_seconds["dex_volumes"] == 1200.0
    assert second.component_age_seconds["fees"] == 1200.0
    assert second.component_age_seconds["options"] == 1200.0
    assert second.stale_components == ["dex_volumes", "fees", "options"]
    on_disk = json.loads((tmp_path / "defillama_fundamentals.json").read_text())
    assert on_disk["components"]["dex_volumes"]["fetched_at"] == "2026-12-28T00:00:00+00:00"
    assert on_disk["data"]["stale_components"] == ["dex_volumes", "fees", "options"]


async def test_component_cache_expires_after_max_stale_age(tmp_path):
    routes = {
        CHAINS_URL: FakeResponse(200, CHAINS_BODY),
        STABLECOINS_URL: FakeResponse(200, STABLECOINS_BODY),
        DEX_URL: FakeResponse(200, EMPTY_OVERVIEW_BODY),
        FEES_URL: FakeResponse(200, EMPTY_OVERVIEW_BODY),
        OPTIONS_URL: FakeResponse(200, EMPTY_OVERVIEW_BODY),
    }
    now = [datetime(2026, 12, 28, 0, 0, tzinfo=UTC)]
    client = make_client(tmp_path, routes, clock=lambda: now[0], max_stale_hours=6.0)
    assert await client.get_defi_fundamentals() is not None

    routes[FEES_URL] = FakeResponse(503, "down")
    now[0] += timedelta(hours=7)
    refreshed = await client.get_defi_fundamentals()

    assert refreshed is not None
    assert refreshed.fees is None
    assert refreshed.macro is not None
    assert "fees" not in refreshed.component_age_seconds

    for url in routes:
        routes[url] = FakeResponse(503, "down")
    now[0] += timedelta(hours=7)
    assert await client.get_defi_fundamentals() is None


async def test_legacy_snapshot_cache_is_read_with_its_snapshot_age(tmp_path):
    routes = {
        CHAINS_URL: FakeResponse(200, CHAINS_BODY),
        STABLECOINS_URL: FakeResponse(200, STABLECOINS_BODY),
        DEX_URL: FakeResponse(200, EMPTY_OVERVIEW_BODY),
        FEES_URL: FakeResponse(200, EMPTY_OVERVIEW_BODY),
        OPTIONS_URL: FakeResponse(200, EMPTY_OVERVIEW_BODY),
    }
    now = datetime(2026, 12, 28, 0, 0, tzinfo=UTC)
    seed = make_client(tmp_path, routes, clock=lambda: now)
    snapshot = await seed.get_defi_fundamentals()
    assert snapshot is not None
    (tmp_path / "defillama_fundamentals.json").write_text(json.dumps({
        "timestamp": now.isoformat(),
        "data": {
            "macro": snapshot.macro.model_dump(),
            "dex_volumes": snapshot.dex_volumes.model_dump(),
            "fees": snapshot.fees.model_dump(),
            "options": snapshot.options.model_dump(),
        },
    }))
    later = now + timedelta(minutes=5)
    client = make_client(tmp_path, {}, clock=lambda: later)

    result = await client.get_defi_fundamentals()

    assert result is not None
    assert result.macro.total_tvl == 100.0
    assert result.component_age_seconds["macro"] == 300.0
    assert result.stale_components == []
    assert client.session.requested == []


def test_stale_component_age_is_visible_in_rendered_market_context():
    formatter = MarketOverviewFormatter(null_logger(), FormatUtils())
    fundamentals = {
        "macro": {"total_tvl": 100.0, "stablecoins_market_cap": 1000.0, "stablecoins_24h_change": 1.0},
        "dex_volumes": {"total_24h": 10.0, "change_1d": 2.0, "top_protocols": []},
        "fees": None,
        "options": None,
        "component_age_seconds": {"macro": 0.0, "dex_volumes": 1200.0},
        "stale_components": ["dex_volumes"],
    }

    rendered = formatter.format_market_overview({"fundamentals": fundamentals})

    dex_line = next(line for line in rendered.splitlines() if "DEX Volume" in line)
    tvl_line = next(line for line in rendered.splitlines() if "TVL:" in line)
    assert "age: 20.0 min" in dex_line
    assert "STALE, treat as historical, not current" in dex_line
    assert "age: 0.0 min" in tvl_line
    assert "STALE" not in tvl_line


def test_market_overview_formats_defi_summary_for_non_btc_eth():
    formatter = MarketOverviewFormatter(null_logger(), FormatUtils())

    rendered = formatter.format_market_overview(
        {
            "market_cap": {"total_usd": 2000.0},
            "defi": {
                "defi_market_cap": 100.0,
                "defi_dominance": 5.0,
                "trading_volume_24h": 10.0,
                "top_coin_name": "ETH",
                "top_coin_defi_dominance": 40.0,
            },
        },
        analyzed_symbol="XRP/USDT",
    )

    assert "### DeFi Market" in rendered
    assert "- DeFi Market Cap: $100" in rendered
    assert "- DeFi Dominance: 5.00%" in rendered
    assert "- DeFi % of Total Market: 5.00%" in rendered
    assert "- Top DeFi Asset: ETH (40.0% of DeFi)" in rendered


async def test_shared_client_injected_into_market_fetchers_refreshes_once(tmp_path):
    routes = {
        CHAINS_URL: FakeResponse(200, CHAINS_BODY),
        STABLECOINS_URL: FakeResponse(200, STABLECOINS_BODY),
        DEX_URL: FakeResponse(200, EMPTY_OVERVIEW_BODY),
        FEES_URL: FakeResponse(200, EMPTY_OVERVIEW_BODY),
        OPTIONS_URL: FakeResponse(200, EMPTY_OVERVIEW_BODY),
    }
    client = make_client(tmp_path, routes)
    fetchers = [
        MarketDataFetcher(null_logger(), defillama_client=client, quote_currency="USDT")
        for _ in range(6)
    ]

    results = await asyncio.gather(*(fetcher.fetch_defi_fundamentals() for fetcher in fetchers))

    assert all(result is results[0] for result in results)
    assert results[0] is not None
    assert len(client.session.requested) == 5
