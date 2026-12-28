
import math
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from src.logger.logger import Logger
from src.platforms.coingecko import CoinGeckoAPI

if TYPE_CHECKING:
    from src.utils.format_utils import FormatUtils


class MarketOverviewFormatter:
    def __init__(self, logger: Logger | None = None, format_utils: "FormatUtils | None" = None):

        self.logger = logger
        if format_utils is None:
            raise ValueError("format_utils is required for MarketOverviewFormatter")
        self.format_utils = format_utils

    @staticmethod
    def _age_suffix(source_updated_at: str) -> str:

        try:
            updated = datetime.fromisoformat(str(source_updated_at))
        except (TypeError, ValueError):
            return ""
        if updated.tzinfo is None:
            updated = updated.replace(tzinfo=UTC)
        hours = (datetime.now(UTC) - updated).total_seconds() / 3600
        if hours > CoinGeckoAPI.SOURCE_STALE_AFTER_HOURS:
            return f" ({hours:.1f} h old) — STALE, treat as historical, not current"
        return f" ({hours:.1f} h old)"

    def format_market_overview(self, market_overview: dict, analyzed_symbol: str | None = None) -> str:

        if not market_overview:
            return ""

        analyzed_coin_symbol = None
        if analyzed_symbol:
            analyzed_coin_symbol = analyzed_symbol.split("/")[0].lower()

        sections = []

        source_updated_at = market_overview.get("source_updated_at")
        if source_updated_at:
            sections.append(f"Market data source updated: {source_updated_at}{self._age_suffix(source_updated_at)}")

        market_cap_data = market_overview.get("market_cap", {})
        if "total_usd" in market_cap_data:
            market_cap = market_cap_data["total_usd"]
            sections.append(f"Total Market Cap: ${self.format_utils.compact(market_cap)}")

        dominance_data = market_overview.get("dominance", {})
        if "btc" in dominance_data:
            btc_dom = dominance_data["btc"]
            sections.append(f"Bitcoin Dominance: {self.format_utils.fmt(btc_dom, 2)}%")

        if "eth" in dominance_data:
            eth_dom = dominance_data["eth"]
            sections.append(f"Ethereum Dominance: {self.format_utils.fmt(eth_dom, 2)}%")

        volume_data = market_overview.get("volume", {})
        total_volume = volume_data.get("total_usd", 0)
        if total_volume:
            sections.append(f"Total Market Volume (24h at source snapshot): ${self.format_utils.compact(total_volume)}")

        if "change_24h" in market_cap_data:
            change = market_cap_data["change_24h"]
            direction = "UP" if change >= 0 else "DOWN"
            sections.append(f"Total Market Cap Change (24h at source snapshot, {direction}): {self.format_utils.fmt(change, 2)}%")

        top_coins = market_overview.get("top_coins", [])
        analyzed_coin_data = None
        other_top_coins = []

        if top_coins and analyzed_coin_symbol:
            for coin in top_coins:
                if coin.get("symbol", "").lower() == analyzed_coin_symbol:
                    analyzed_coin_data = coin
                else:
                    other_top_coins.append(coin)
        else:
            other_top_coins = top_coins

        if analyzed_coin_data:
            position_summary = self._format_analyzed_coin_position(
                analyzed_coin_data,
                market_cap_data.get("total_usd", 0),
                total_volume
            )
            if position_summary:
                sections.append(position_summary)

        if other_top_coins and analyzed_coin_symbol not in ("btc", "eth"):
            top_coins_summary = self._format_top_coins_summary(
                other_top_coins[:5],
                total_volume
            )
            if top_coins_summary:
                sections.append(top_coins_summary)

        defi_data = market_overview.get("defi", {})
        if defi_data and analyzed_coin_symbol not in ("btc", "eth"):
            total_market_cap = market_cap_data.get("total_usd", 0)
            defi_summary = self._format_defi_summary(defi_data, total_market_cap)
            if defi_summary:
                sections.append(defi_summary)

        fundamentals = market_overview.get("fundamentals")
        if fundamentals:
            fundamentals_summary = self._format_onchain_fundamentals(fundamentals)
            if fundamentals_summary:
                sections.append(fundamentals_summary)

        if sections:
            return "## Market Overview\n" + "\n".join(section if section.startswith("###") else f"- {section}" for section in sections)

        return ""

    @staticmethod
    def _defi_age_suffix(ages: object, stale: object, component: str) -> str:
        if not isinstance(ages, dict) or component not in ages:
            return ""
        try:
            age = float(ages[component])
        except (TypeError, ValueError):
            return ""
        if not math.isfinite(age) or age < 0:
            return ""
        suffix = f" (age: {age / 60:.1f} min"
        if isinstance(stale, list) and component in stale:
            suffix += " — STALE, treat as historical, not current"
        return suffix + ")"

    def _format_onchain_fundamentals(self, fundamentals: dict) -> str:

        if not fundamentals:
            return ""

        lines = ["### On-Chain Fundamentals (DefiLlama)"]
        ages = fundamentals.get("component_age_seconds", {})
        stale = fundamentals.get("stale_components", [])
        macro = fundamentals.get("macro", {})
        if macro:
            tvl = macro.get("total_tvl", 0)
            stables = macro.get("stablecoins_market_cap", 0)
            stable_change = macro.get("stablecoins_24h_change", 0)

            macro_age = self._defi_age_suffix(ages, stale, "macro")
            if tvl:
                lines.append(f"- TVL: ${self.format_utils.compact(tvl)}{macro_age}")
            if stables:
                lines.append(f"- Dry Powder (Stablecoins): ${self.format_utils.compact(stables)} ({stable_change:+.1f}%){macro_age}")

        activity_lines = []
        dex_data = fundamentals.get("dex_volumes", {})
        if dex_data and dex_data.get("total_24h"):
            dex_vol = dex_data.get("total_24h", 0)
            dex_change = dex_data.get("change_1d", 0)
            top_dex = dex_data.get("top_protocols", [])
            top_dex_str = f" (Top: {top_dex[0].get('name')} ${self.format_utils.compact(top_dex[0].get('total24h', 0))})" if top_dex else ""
            dex_age = self._defi_age_suffix(ages, stale, "dex_volumes")
            activity_lines.append(f"- DEX Volume (24h): ${self.format_utils.compact(dex_vol)}{top_dex_str} | 24h Change: {dex_change:+.1f}%{dex_age}")

        fees_data = fundamentals.get("fees", {})
        if fees_data and fees_data.get("total_24h_fees"):
            fees = fees_data.get("total_24h_fees", 0)
            top_earner = fees_data.get("top_earners", [])
            top_earner_str = f" (Top: {top_earner[0].get('name')} ${self.format_utils.compact(top_earner[0].get('total24h', 0))})" if top_earner else ""
            fees_age = self._defi_age_suffix(ages, stale, "fees")
            activity_lines.append(f"- Protocol Fees (24h): ${self.format_utils.compact(fees)}{top_earner_str}{fees_age}")

        if activity_lines:
            lines.extend(line.replace("    - ", "- ", 1) for line in activity_lines)

        options_data = fundamentals.get("options", {})
        if options_data and options_data.get("notional_volume_24h", 0) > 0:
            notional = options_data.get("notional_volume_24h", 0)
            premium = options_data.get("premium_volume_24h", 0)
            options_age = self._defi_age_suffix(ages, stale, "options")
            lines.append(f"- Options (24h){options_age}:")
            lines.append(f"- Options Notional Volume: ${self.format_utils.compact(notional)}")
            if premium > 0:
                lines.append(f"- Options Premium Volume: ${self.format_utils.compact(premium)}")

        return "\n".join(lines)

    def _format_defi_summary(self, defi_data: dict, total_market_cap: float) -> str:

        if not defi_data:
            return ""

        try:
            defi_mcap = float(defi_data.get("defi_market_cap", 0))
            defi_dom = float(defi_data.get("defi_dominance", 0))
            defi_vol = float(defi_data.get("trading_volume_24h", 0))

            lines = [
                "### DeFi Market",
                f"- DeFi Market Cap: ${self.format_utils.compact(defi_mcap)}",
                f"- DeFi Dominance: {defi_dom:.2f}%"
            ]

            if total_market_cap > 0:
                defi_pct_of_total = (defi_mcap / total_market_cap * 100)
                lines.append(f"- DeFi % of Total Market: {defi_pct_of_total:.2f}%")

            if defi_vol > 0:
                lines.append(f"- 24h DeFi Volume: ${self.format_utils.compact(defi_vol)}")

            top_coin = defi_data.get("top_coin_name")
            top_coin_dom = defi_data.get("top_coin_defi_dominance")
            if top_coin and top_coin_dom:
                lines.append(f"- Top DeFi Asset: {top_coin} ({top_coin_dom:.1f}% of DeFi)")

            return "\n".join(lines)
        except (ValueError, TypeError) as e:
            if self.logger:
                self.logger.warning("Error formatting DeFi summary: %s", e)
            return ""

    def _format_analyzed_coin_position(self, coin_data: dict, total_market_cap: float, total_volume: float) -> str:

        if not coin_data:
            return ""

        symbol = coin_data.get("symbol", "?").upper()
        name = coin_data.get("name", symbol)
        rank = coin_data.get("market_cap_rank", "?")
        market_cap = coin_data.get("market_cap", 0)
        coin_volume = coin_data.get("total_volume", 0)
        circ_supply = coin_data.get("circulating_supply", 0)
        max_supply = coin_data.get("max_supply")

        lines = [f"### {symbol} ({name}) Market Position"]

        if rank and market_cap and total_market_cap:
            market_share = (market_cap / total_market_cap * 100) if total_market_cap > 0 else 0
            lines.append(f"- Rank: #{rank} | Market Cap: ${self.format_utils.compact(market_cap)} ({market_share:.2f}% of total)")

        if coin_volume and total_volume:
            volume_share = (coin_volume / total_volume * 100) if total_volume > 0 else 0
            lines.append(f"- 24h Volume: ${self.format_utils.compact(coin_volume)} ({volume_share:.2f}% of total market volume)")

        if circ_supply:
            if max_supply:
                supply_pct = (circ_supply / max_supply * 100)
                lines.append(f"- Supply: {self.format_utils.compact(circ_supply)} circulating / {self.format_utils.compact(max_supply)} max ({supply_pct:.1f}%)")
            else:
                lines.append(f"- Circulating Supply: {self.format_utils.compact(circ_supply)} (no max supply)")

        mcap_change_24h = coin_data.get("market_cap_change_percentage_24h", 0)
        if mcap_change_24h:
            direction = "UP" if mcap_change_24h >= 0 else "DOWN"
            lines.append(f"- Market Cap 24h Change ({direction}): {mcap_change_24h:+.2f}%")

        return "\n".join(lines)

    def _format_top_coins_summary(self, top_coins: list, total_volume: float = 0) -> str:

        if not top_coins:
            return ""

        lines = ["### Top Coins Status (Market Leaders)"]
        for coin in top_coins:
            symbol = coin.get("symbol", "?").upper()
            name = coin.get("name", symbol)
            rank = coin.get("market_cap_rank", "?")
            price = coin.get("current_price", 0)
            change_1h = coin.get("price_change_percentage_1h_in_currency", 0)
            change_24h = coin.get("price_change_percentage_24h", 0)
            change_7d = coin.get("price_change_percentage_7d_in_currency", 0)
            ath = coin.get("ath", 0)
            ath_pct = coin.get("ath_change_percentage", 0)
            ath_date = coin.get("ath_date", "")
            coin_volume = coin.get("total_volume", 0)

            ath_date_str = ""
            if ath_date:
                try:
                    dt = datetime.fromisoformat(ath_date)
                    ath_date_str = dt.strftime("%b %d, %Y")
                except (ValueError, TypeError):
                    pass

            line_parts = [f"- #{rank} {symbol} ({name}): ${price:,.2f}"]

            momentum_parts = []
            if change_1h:
                momentum_parts.append(f"{change_1h:+.1f}% 1h")
            if change_24h is not None:
                momentum_parts.append(f"{change_24h:+.2f}% 24h")
            if change_7d:
                momentum_parts.append(f"{change_7d:+.1f}% 7d")

            if momentum_parts:
                line_parts.append(f"({', '.join(momentum_parts)})")

            if coin_volume and total_volume:
                volume_share = (coin_volume / total_volume * 100)
                line_parts.append(f"| Vol: {volume_share:.1f}% of market")

            if ath and ath_pct:
                ath_info = f"| ATH: ${ath:,.2f}"
                if ath_date_str:
                    ath_info += f" ({ath_date_str})"
                ath_info += f", now {ath_pct:+.1f}%"
                line_parts.append(ath_info)

            lines.append(" ".join(line_parts))

        return "\n".join(lines)
