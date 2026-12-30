
from __future__ import annotations

from typing import TYPE_CHECKING

from src.logger.logger import Logger

if TYPE_CHECKING:
    from src.platforms.defillama import DeFiFundamentalsData, DefiLlamaClient


class MarketDataFetcher:
    def __init__(self, logger: Logger, coingecko_api=None, exchange_manager=None, market_api=None,
                 defillama_client: DefiLlamaClient | None = None, *, quote_currency: str):
        # pylint: disable=too-many-arguments

        self.logger = logger
        self.coingecko_api = coingecko_api
        self.exchange_manager = exchange_manager
        self.market_api = market_api
        self.defillama_client = defillama_client
        self.quote_currency = quote_currency

    async def fetch_global_market_data(self) -> dict | None:

        if not self.coingecko_api:
            self.logger.error("CoinGecko API client not initialized")
            return None

        try:
            return await self.coingecko_api.get_global_market_data()
        except Exception as e:  # noqa: BLE001
            self.logger.error("Error fetching global market data: %s", e)
            return None

    async def fetch_defi_fundamentals(self) -> DeFiFundamentalsData | None:

        if not self.defillama_client:
            return None

        try:
            data = await self.defillama_client.get_defi_fundamentals()
            return data

        except Exception as e:  # noqa: BLE001
            self.logger.error("Error fetching DeFi fundamentals: %s", e)
            return None

    async def fetch_price_data(self, top_coins: list[str]) -> dict | None:

        price_data = None
        try:
            price_data = await self._try_ccxt_price_data(top_coins)
        except Exception as e:  # noqa: BLE001
            self.logger.error("Error fetching CCXT price data: %s", e)

        return price_data


    async def _try_ccxt_price_data(self, top_coins: list[str]) -> dict | None:

        if not (self.exchange_manager and self.exchange_manager.exchanges):
            return None

        exchange = self._select_exchange()
        if not exchange:
            return None

        try:
            from src.analyzer.data_fetcher import (
                DataFetcher,  # pylint: disable=import-outside-toplevel
            )

            data_fetcher = DataFetcher(exchange=exchange, logger=self.logger)
            symbols = [f"{coin}/{self.quote_currency}" for coin in top_coins]
            self.logger.debug("Fetching data for top coins: %s", symbols)

            price_data = await data_fetcher.fetch_multiple_tickers(symbols)
            self.logger.debug("Fetched price data for %s symbols using CCXT", len(symbols))
            return price_data
        except Exception as e:  # noqa: BLE001
            self.logger.warning("Failed to fetch ticker data via CCXT: %s", e)
            return None

    def _select_exchange(self):

        manager = self.exchange_manager
        for exchange_id in manager.exchange_names:  # type: ignore
            exchange = manager.exchanges.get(exchange_id)  # type: ignore
            if exchange is not None and exchange.has.get("fetchTickers", False):
                self.logger.debug("Using %s exchange for market data", exchange_id)
                return exchange

        for exchange_id, exchange in manager.exchanges.items():  # type: ignore
            if exchange.has.get("fetchTickers", False):
                self.logger.debug("Using %s exchange for market data", exchange_id)
                return exchange

        return None
