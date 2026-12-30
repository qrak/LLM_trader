
from datetime import UTC, datetime
from typing import Any

from src.logger.logger import Logger

from ..market_metrics_calculator import MarketMetricsCalculator
from .long_term_formatter import LongTermFormatter
from .market_overview_formatter import MarketOverviewFormatter


class MarketFormatter:
    def __init__(
        self,
        logger: Logger | None = None,
        format_utils=None,
        config=None,
        token_counter=None,
        overview_formatter: MarketOverviewFormatter | None = None,
        long_term_formatter: LongTermFormatter | None = None
    ):

        self.logger = logger
        if format_utils is None:
            from src.utils.format_utils import FormatUtils
            format_utils = FormatUtils()
        self.format_utils = format_utils
        self.config = config
        self.token_counter = token_counter

        self.overview_formatter = overview_formatter
        self.long_term_formatter = long_term_formatter

    def _format_snapshot_timestamp(self, timestamp_ms: int | None) -> str:

        if not timestamp_ms:
            return "Unavailable"

        snapshot_dt = datetime.fromtimestamp(timestamp_ms / 1000, tz=UTC)
        return snapshot_dt.strftime("%Y-%m-%d %H:%M:%S UTC")

    def _format_signed_number(self, value: float | None, precision: int = 3) -> str:

        if value is None:
            return "N/A"
        return f"{value:+.{precision}f}"

    def _format_order_book_sentiment(self, imbalance: float) -> str:

        if imbalance > 0.3:
            return "Strong Buy Pressure"
        if imbalance > 0.1:
            return "Moderate Buy Pressure"
        if imbalance < -0.3:
            return "Strong Sell Pressure"
        if imbalance < -0.1:
            return "Moderate Sell Pressure"
        return "Balanced"

    def _format_quote_value(self, value: float, quote_currency: str) -> str:

        currency_symbol = "$" if quote_currency in ["USD", "USDT", "USDC"] else f"{quote_currency} "
        return f"{currency_symbol}{self.format_utils.fmt_price(value, grouping=False)}"

    def format_microstructure_snapshot_notice(self, timeframe: str, microstructure: dict[str, Any]) -> str:

        snapshot_context = microstructure.get("snapshot_context", {})
        if not snapshot_context.get("is_live_snapshot"):
            return ""

        lines = ["### Snapshot Scope"]
        lines.append("- Scope: Point-in-time exchange snapshot captured during this analysis cycle")
        lines.append(f"- Timeframe Guardrail: Not aggregated over the configured {timeframe} timeframe")
        delta = (microstructure.get("order_book") or {}).get("delta_from_previous_snapshot")
        if delta and delta.get("imbalance") is not None:
            lines.append(
                "- Delta Basis: Changes compare only against the immediately previous analysis snapshot for this symbol"
            )
        else:
            lines.append("- Delta Basis: no comparable previous snapshot for this symbol, so no deltas are shown")
        return "\n".join(lines)


    def format_coin_details_section(self, coin_details: dict[str, Any], max_description_tokens: int = 256) -> str:

        if not coin_details:
            return ""

        section = "## Cryptocurrency Details\n"

        if coin_details.get("full_name"):
            section += f"- {coin_details['full_name']}"
            if coin_details.get("coin_name"):
                section += f" ({coin_details['coin_name']} Project)"
            section += "\n"

        include_description = self.config.INCLUDE_COIN_DESCRIPTION if self.config else False
        if include_description:
            description = coin_details.get("description", "")
            if description:
                description_tokens = self.token_counter.count_tokens(description)  # type: ignore[reportOptionalMemberAccess]

                if description_tokens > max_description_tokens:
                    description = self._truncate_description_by_tokens(description, max_description_tokens)

                section += f"\nProject Description:\n{description}\n"

        return section

    def _truncate_description_by_tokens(self, description: str, max_tokens: int) -> str:

        sentences = description.split(". ")
        truncated = ""

        for i, sentence in enumerate(sentences):
            test_text = truncated + (sentence if sentence.endswith(".") else sentence + ".")
            if i < len(sentences) - 1:
                test_text += " "

            if self.token_counter.count_tokens(test_text) > max_tokens:  # type: ignore[reportOptionalMemberAccess]
                if not truncated:
                    words = sentence.split()
                    for j, _ in enumerate(words):
                        test_word_text = " ".join(words[:j+1]) + "..."
                        if self.token_counter.count_tokens(test_word_text) > max_tokens:  # type: ignore[reportOptionalMemberAccess]
                            if j == 0:
                                return sentence[:50] + "..."
                            return " ".join(words[:j]) + "..."
                    return sentence + "..."
                return truncated.rstrip() + "..."

            truncated = test_text

        return truncated

    def format_ticker_data(self, ticker_data: dict, symbol: str) -> str:

        if not ticker_data:
            return ""

        lines = [f"## {symbol} Real-Time Ticker Data:"]

        vwap = ticker_data.get("VWAP")
        last = ticker_data.get("LAST")
        if vwap:
            lines.append(f"- VWAP (24h): ${self.format_utils.fmt_price(vwap, grouping=False)}")
        if last and vwap:
            vwap_diff = (last - vwap) / vwap * 100
            direction = "above" if vwap_diff >= 0 else "below"
            lines.append(f"- Current Price vs VWAP: {vwap_diff:+.2f}% ({direction})")

        bid = ticker_data.get("BID")
        ask = ticker_data.get("ASK")
        if bid and ask:
            spread = ask - bid
            spread_pct = (spread / bid * 100) if bid > 0 else 0
            lines.append(f"- Bid/Ask Spread: ${self.format_utils.fmt_price(spread, grouping=False)} ({spread_pct:.3f}%)")
            lines.append(
                f"- Best Bid: ${self.format_utils.fmt_price(bid, grouping=False)} | "
                f"Best Ask: ${self.format_utils.fmt_price(ask, grouping=False)}"
            )

        volume = ticker_data.get("VOLUME24HOUR")
        quote_volume = ticker_data.get("QUOTEVOLUME24HOUR")
        if volume:
            lines.append(f"- 24h Volume: {self.format_utils.fmt(volume, precision=2)} {symbol.split('/')[0]}")
        if quote_volume:
            lines.append(f"- 24h Quote Volume: ${self.format_utils.fmt(quote_volume)}")

        bid_volume = ticker_data.get("BIDVOLUME")
        ask_volume = ticker_data.get("ASKVOLUME")
        if bid_volume and ask_volume:
            total_depth = bid_volume + ask_volume
            bid_pct = (bid_volume / total_depth * 100) if total_depth > 0 else 0
            lines.append(
                f"- Liquidity at Best Levels: {self.format_utils.fmt(bid_volume + ask_volume, precision=2)} "
                f"({bid_pct:.1f}% bid / {100-bid_pct:.1f}% ask)"
            )

        high = ticker_data.get("HIGH24HOUR")
        low = ticker_data.get("LOW24HOUR")
        if high and low and last:
            range_size = high - low
            range_pct = (range_size / low * 100) if low > 0 else 0
            position_in_range = ((last - low) / range_size * 100) if range_size > 0 else 50
            lines.append(
                f"- 24h Range: ${self.format_utils.fmt_price(low, grouping=False)} - "
                f"${self.format_utils.fmt_price(high, grouping=False)} ({range_pct:.2f}% range)"
            )
            lines.append(f"- LIVE ticker last position in 24h range: {position_in_range:.1f}%")

        return "\n".join(lines)


    def format_market_period_metrics(self, market_metrics: dict, timeframe: str) -> str:

        if not market_metrics:
            return ""
        frame_labels = {label for label, _target in MarketMetricsCalculator.PERIODS}
        rows: list[str] = []
        for period, period_data in market_metrics.items():
            metrics = (period_data or {}).get("metrics") or {}
            if not metrics:
                continue
            unit = timeframe if period in frame_labels else "daily"
            count = metrics.get("data_points")
            span = f"{count} closed {unit} candles" if count else f"{unit} candles"
            parts = []
            change = metrics.get("price_change_percent")
            if change is not None:
                parts.append(f"close change first->last {change:+.2f}%")
            low, high, last = metrics.get("lowest_price"), metrics.get("highest_price"), metrics.get("last_price")
            if low and high and last and high > low:
                parts.append(
                    f"LAST CLOSE only (not live): {self.format_utils.fmt_price(last, grouping=False)} at "
                    f"{(last - low) / (high - low) * 100:.0f}% of this window"
                )
            if metrics.get("avg_price"):
                parts.append(f"average close {self.format_utils.fmt_price(metrics['avg_price'], grouping=False)}")
            if metrics.get("total_volume"):
                parts.append(f"volume {self.format_utils.fmt(metrics['total_volume'])}")
            if parts:
                label = str(metrics.get("period") or period)
                rows.append(f"- {label} ({span}): " + " | ".join(parts))
        if not rows:
            return ""
        return "### Windows (window high and low are rows of the Price Level Ladder)\n" + "\n".join(rows)

    def format_order_book_depth(self, order_book: dict, symbol: str, timeframe: str) -> str:

        if not order_book or "error" in order_book:
            return ""

        base_currency = symbol.split("/")[0] if "/" in symbol else ""
        quote_currency = symbol.split("/")[1] if "/" in symbol else ""

        lines = ["### Order Book"]
        if order_book.get("timestamp"):
            lines.append(f"- Snapshot Timestamp: {self._format_snapshot_timestamp(order_book.get('timestamp'))}")
        levels_analyzed = order_book.get("levels_analyzed")
        if levels_analyzed:
            lines.append(
                f"- Visible Levels Analyzed: {levels_analyzed} per side "
                f"(live snapshot, not {timeframe} aggregation)"
            )

        spread = order_book.get("spread")
        spread_pct = order_book.get("spread_percent")
        bid_depth = order_book.get("bid_depth", 0)
        ask_depth = order_book.get("ask_depth", 0)
        total_depth = bid_depth + ask_depth
        if spread is not None and spread_pct is not None:
            lines.append(
                f"- Spread & Depth: {self._format_quote_value(spread, quote_currency)} ({spread_pct:.3f}%) | "
                f"Total Depth: {self.format_utils.fmt(total_depth)} {base_currency} "
                f"({self.format_utils.fmt(bid_depth)} bid / {self.format_utils.fmt(ask_depth)} ask)"
            )

        imbalance = order_book.get("imbalance")
        depth_by_level = order_book.get("depth_by_level", {})
        top_10 = depth_by_level.get("10")
        if imbalance is not None:
            top_10_str = f" | Top 10 Imbalance: {top_10.get('imbalance', 0):+.3f}" if top_10 else ""
            lines.append(
                f"- Imbalance: {imbalance:+.3f} ({self._format_order_book_sentiment(imbalance)}){top_10_str}"
            )

        largest_bid_wall = order_book.get("largest_bid_wall")
        largest_ask_wall = order_book.get("largest_ask_wall")
        if largest_bid_wall or largest_ask_wall:
            walls = []
            if largest_bid_wall:
                walls.append(
                    f"Bid Wall: {self.format_utils.fmt(largest_bid_wall.get('amount', 0))} {base_currency} @ "
                    f"{self._format_quote_value(largest_bid_wall.get('price', 0), quote_currency)}"
                )
            if largest_ask_wall:
                walls.append(
                    f"Ask Wall: {self.format_utils.fmt(largest_ask_wall.get('amount', 0))} {base_currency} @ "
                    f"{self._format_quote_value(largest_ask_wall.get('price', 0), quote_currency)}"
                )
            lines.append(f"- Liquidity Walls: {' | '.join(walls)}")

        delta = order_book.get("delta_from_previous_snapshot")
        if delta and delta.get("imbalance") is not None:
            lines.append(
                f"- Snapshot Delta: Imbalance {self._format_signed_number(delta.get('imbalance'))} | "
                f"Bid Depth {self._format_signed_number(delta.get('bid_depth'))} | "
                f"Ask Depth {self._format_signed_number(delta.get('ask_depth'))} {base_currency}"
            )

        return "\n".join(lines)

    def format_trade_flow(self, trades: dict, symbol: str) -> str:

        if not trades or "error" in trades:
            return ""

        base_currency = symbol.split("/")[0] if "/" in symbol else ""

        lines = ["### Recent Trades"]

        total_trades = trades.get("total_trades", 0)
        velocity = trades.get("trade_velocity")
        time_span = trades.get("time_span_minutes")
        if total_trades:
            time_context = f" (last {time_span:.1f} min)" if time_span else ""
            lines.append(f"- Total Recent Trades: {total_trades}{time_context}")
        if velocity:
            lines.append(f"- Trade Velocity: {velocity:.2f} trades/minute")

        buy_volume = trades.get("buy_volume", 0)
        sell_volume = trades.get("sell_volume", 0)
        buy_sell_ratio = trades.get("buy_sell_ratio")
        buy_pressure = trades.get("buy_pressure_percent")

        if buy_volume and sell_volume:
            lines.append(f"- Buy Volume: {self.format_utils.fmt(buy_volume)} {base_currency}")
            lines.append(f"- Sell Volume: {self.format_utils.fmt(sell_volume)} {base_currency}")

        if buy_sell_ratio:
            lines.append(f"- Buy/Sell Ratio: {buy_sell_ratio:.2f}")

        if buy_pressure is not None:
            if buy_pressure > 60:
                sentiment = "Strong Buying"
            elif buy_pressure > 52:
                sentiment = "Moderate Buying"
            elif buy_pressure < 40:
                sentiment = "Strong Selling"
            elif buy_pressure < 48:
                sentiment = "Moderate Selling"
            else:
                sentiment = "Balanced"
            lines.append(f"- Buy Pressure: {buy_pressure:.1f}% ({sentiment})")

        avg_trade_size = trades.get("avg_trade_size")
        if avg_trade_size:
            lines.append(f"- Average Trade Size: {self.format_utils.fmt(avg_trade_size)} {base_currency}")

        return "\n".join(lines)

    def format_funding_rate(self, funding: dict[str, Any] | None) -> str:

        venue = "BTC Perpetual"
        if funding is not None:
            exchange_name = funding.get("exchange_name")
            symbol = funding.get("symbol")
            if isinstance(exchange_name, str) and isinstance(symbol, str):
                venue = f"{exchange_name} {symbol.replace('/', '')} Perpetual"
        header = f"## BTC Funding — {venue} (BTC market context only)"
        if funding is None:
            return f"{header}\n- Unavailable this cycle. Do not reuse funding from a previous thesis."

        rate_pct = funding["funding_rate_percent"]
        timestamp = datetime.fromtimestamp(funding["funding_timestamp"] / 1000, tz=UTC)
        payer = "longs pay shorts" if rate_pct > 0 else "shorts pay longs" if rate_pct < 0 else "no payment at zero"
        return f"{header}\n- Reported funding rate: {rate_pct:+.6f}% ({payer}); snapshot {timestamp:%Y-%m-%d %H:%M:%S} UTC."
