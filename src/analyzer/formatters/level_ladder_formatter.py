
import math
from typing import TYPE_CHECKING, Any

from src.trading.threshold_defaults import apply_defaults
from src.utils.data_utils import get_indicator_value

from ..market_metrics_calculator import MarketMetricsCalculator
from ..technical_calculator import TechnicalCalculator

if TYPE_CHECKING:
    from src.utils.format_utils import FormatUtils


class PriceLevelLadderFormatter:
    NEXT_CANDLE = "next-candle pivot"
    BOUNDARY_FADE_ATR_MULTIPLE = 0.5
    BOUNDARY_FADE_CAP_ATR = 2.0
    RANGING_CHOPPINESS = 61.8
    TRANSITIONAL_CHOPPINESS = 38.2
    NON_LEVEL_PREFIXES = (
        "1x ATR volatility reference",
        "classic pivot P ",
        "Fibonacci pivot P ",
        "SMA",
        "VWAP",
        "TWAP",
        "Bollinger",
        "Keltner",
        "Parabolic SAR",
        "Chandelier",
        "Ichimoku",
    )

    def __init__(self, format_utils: "FormatUtils") -> None:

        self.format_utils = format_utils

    def format_ladder(
        self,
        context: Any,
        timeframe: str,
        fee: float | None = None,
        adx_strong_threshold: float | None = None,
    ) -> str:

        price = self._positive(context.current_price)
        td = context.technical_data or {}
        atr = self._positive(get_indicator_value(td, "atr"))
        grouped = self.grouped_levels(context, timeframe)
        if not grouped and price is None:
            return ""
        below, above = (
            self.nearest_qualifying_levels(context, timeframe, price, grouped)
            if price is not None
            else (None, None)
        )
        ordered = sorted(grouped, key=lambda k: grouped[k][0], reverse=True)
        lines = [f"### Price Level Ladder (highest first; distance = level minus live price{'' if price else ', live price unavailable'})"]
        live_written = price is None
        for key in ordered:
            value, rows = grouped[key]
            if not live_written and price is not None and value < price:
                lines.append(f">>> live price {self.format_utils.fmt_price(price, grouping=False)} <<<")
                live_written = True
            marker = ""
            if below is not None and value == below[0]:
                marker = " [nearest qualifying below live]"
            elif above is not None and value == above[0]:
                marker = " [nearest qualifying above live]"
            if fee is not None and price is not None and marker:
                margin = (abs(value - price) / price - 2 * fee) * 100
                marker = f" | move minus round-trip fee {margin:+.4f} pp{marker}"
            lines.append(f"{key} | {'; '.join(rows)}{self._distance(value, price, atr)}{marker}")
        if not live_written:
            lines.append(f">>> live price {self.format_utils.fmt_price(price, grouping=False)} <<<")
        position = self._donchian_position(td, price)
        if position:
            lines.append(position)
        lines.extend(self._boundary_fade_lines(context, adx_strong_threshold))
        missing = [
            side for side, key in (("support", "retested_support"), ("resistance", "retested_resistance"))
            if self._positive(get_indicator_value(td, key)) is None
        ]
        if missing:
            lines.append(f"Retested S/R ({TechnicalCalculator.RETEST_WINDOW} bars): no {' or '.join(missing)} level this cycle")
        if atr is None:
            lines.append("ATR(20) unavailable — new BUY/SELL must HOLD.")
        return "\n".join(lines)

    def boundary_fade_eligibility(
        self, context: Any, adx_strong_threshold: float | None = None
    ) -> dict[str, dict[str, Any]]:

        td = context.technical_data or {}
        price = self._positive(context.current_price)
        atr = self._positive(get_indicator_value(td, "atr"))
        bounds = self.donchian_bounds(td)
        threshold = self._boundary_threshold(adx_strong_threshold)
        chop = self._finite(get_indicator_value(td, "choppiness"))
        adx = self._finite(get_indicator_value(td, "adx"))
        plus_di = self._finite(get_indicator_value(td, "plus_di"))
        minus_di = self._finite(get_indicator_value(td, "minus_di"))
        if chop is None:
            regime_allowed = False
        elif chop > self.RANGING_CHOPPINESS:
            regime_allowed = True
        elif chop < self.TRANSITIONAL_CHOPPINESS:
            regime_allowed = False
        else:
            regime_allowed = (
                threshold is not None and adx is not None
                and plus_di is not None and minus_di is not None and adx < threshold
            )
        available = price is not None and atr is not None and bounds is not None
        result: dict[str, dict[str, Any]] = {}
        for side in ("LONG", "SHORT"):
            edge: float | None = None
            target: float | None = None
            distance_atr: float | None = None
            in_channel = False
            if available:
                lower, upper = bounds  # type: ignore[misc]
                edge, target = (lower, upper) if side == "LONG" else (upper, lower)
                distance_atr = ((price - edge) if side == "LONG" else (edge - price)) / atr  # type: ignore[operator]
                in_channel = lower <= price <= upper  # type: ignore[operator]
            eligible = bool(
                available and regime_allowed and in_channel
                and distance_atr is not None
                and distance_atr <= self.BOUNDARY_FADE_ATR_MULTIPLE
            )
            result[side] = {
                "available": available,
                "eligible": eligible,
                "regime_allowed": regime_allowed,
                "in_channel": in_channel,
                "edge": edge,
                "target": target,
                "distance_atr": distance_atr,
                "max_atr": self.BOUNDARY_FADE_ATR_MULTIPLE,
                "atr": atr,
            }
        return result

    def _boundary_fade_lines(
        self, context: Any, adx_strong_threshold: float | None
    ) -> list[str]:

        info = self.boundary_fade_eligibility(context, adx_strong_threshold)
        threshold = self._boundary_threshold(adx_strong_threshold)
        header = "Boundary fade eligibility:"
        if info["LONG"]["available"]:
            threshold_text = f"; ADX_STRONG {threshold:g}" if threshold is not None else ""
            header = (
                "Boundary fade eligibility (bot-checked on unrounded values; "
                f"max 0.5000 ATR{threshold_text}):"
            )
        lines = [header]
        for side in ("LONG", "SHORT"):
            row = info[side]
            if not row["available"]:
                lines.append(f"- {side} boundary fade: NO | inputs unavailable")
                continue
            status = "YES" if row["eligible"] else "NO"
            edge_label = "Donchian low" if side == "LONG" else "Donchian high"
            target_label = "Donchian high" if side == "LONG" else "Donchian low"
            parts = [
                f"{side} boundary fade: {status}",
                f"edge {edge_label}",
                f"distance {row['distance_atr']:.4f} ATR",
                f"max {row['max_atr']:.4f} ATR",
                f"regime allows: {'YES' if row['regime_allowed'] else 'NO'}",
            ]
            if row["eligible"]:
                parts.append(f"target: {target_label} row")
            elif not row["in_channel"]:
                parts.append("live price outside channel")
            lines.append("- " + " | ".join(parts))
        return lines

    def _boundary_threshold(self, adx_strong_threshold: float | None) -> float | None:

        value = (
            apply_defaults(None)["adx_strong_threshold"]
            if adx_strong_threshold is None
            else adx_strong_threshold
        )
        return self._finite(value)

    def grouped_levels(self, context: Any, timeframe: str) -> dict[str, tuple[float, list[str]]]:

        td = context.technical_data or {}
        price = self._positive(context.current_price)
        atr = self._positive(get_indicator_value(td, "atr"))
        grouped: dict[str, tuple[float, list[str]]] = {}
        for value, source in self._collect(context, timeframe, price, atr):
            key = self.format_utils.fmt_price(value, grouping=False)
            if key not in grouped:
                grouped[key] = (value, [])
            grouped[key][1].append(source)
        return grouped

    def nearest_qualifying_levels(
        self,
        context: Any,
        timeframe: str,
        price: float,
        grouped: dict[str, tuple[float, list[str]]] | None = None,
        structural: bool = False,
    ) -> tuple[tuple[float, list[str]] | None, tuple[float, list[str]] | None]:

        levels = grouped if grouped is not None else self.grouped_levels(context, timeframe)
        below: list[tuple[float, list[str]]] = []
        above: list[tuple[float, list[str]]] = []
        for value, sources in levels.values():
            qualifying = [source for source in sources if not source.startswith(self.NON_LEVEL_PREFIXES)]
            if structural:
                qualifying = [x for x in qualifying if not x.startswith(("classic pivot", "Fibonacci pivot"))]
            if not qualifying:
                continue
            if value < price:
                below.append((value, qualifying))
            elif value > price:
                above.append((value, qualifying))
        support = max(below, key=lambda row: row[0]) if below else None
        resistance = min(above, key=lambda row: row[0]) if above else None
        return support, resistance

    def _collect(self, context: Any, timeframe: str, price: float | None, atr: float | None) -> list[tuple[float, str]]:

        td = context.technical_data or {}
        tf = timeframe
        level = TechnicalCalculator.LEVEL_WINDOW
        average = TechnicalCalculator.PRICE_AVERAGE_WINDOW
        sources = [
            ("retested_resistance", f"retested resistance ({TechnicalCalculator.RETEST_WINDOW} {tf} candles)"),
            ("retested_support", f"retested support ({TechnicalCalculator.RETEST_WINDOW} {tf} candles)"),
            ("pivot_point", f"classic pivot P {tf} ({self.NEXT_CANDLE})"),
            ("pivot_r1", f"classic pivot R1 {tf} ({self.NEXT_CANDLE})"),
            ("pivot_r2", f"classic pivot R2 {tf} ({self.NEXT_CANDLE})"),
            ("pivot_r3", f"classic pivot R3 {tf} ({self.NEXT_CANDLE})"),
            ("pivot_s1", f"classic pivot S1 {tf} ({self.NEXT_CANDLE})"),
            ("pivot_s2", f"classic pivot S2 {tf} ({self.NEXT_CANDLE})"),
            ("pivot_s3", f"classic pivot S3 {tf} ({self.NEXT_CANDLE})"),
            ("fib_pivot_point", f"Fibonacci pivot P {tf} ({self.NEXT_CANDLE})"),
            ("fib_pivot_r1", f"Fibonacci pivot R1 {tf} ({self.NEXT_CANDLE})"),
            ("fib_pivot_r2", f"Fibonacci pivot R2 {tf} ({self.NEXT_CANDLE})"),
            ("fib_pivot_s1", f"Fibonacci pivot S1 {tf} ({self.NEXT_CANDLE})"),
            ("fib_pivot_s2", f"Fibonacci pivot S2 {tf} ({self.NEXT_CANDLE})"),
            ("sma_20", f"SMA20 {tf}"),
            ("sma_50", f"SMA50 {tf}"),
            ("sma_200", f"SMA200 {tf}"),
            ("bb_upper", f"Bollinger upper band {tf}"),
            ("bb_middle", f"Bollinger middle band {tf}"),
            ("bb_lower", f"Bollinger lower band {tf}"),
            ("kc_upper", f"Keltner upper band {tf}"),
            ("kc_lower", f"Keltner lower band {tf}"),
            ("vwap", f"VWAP ({average} {tf} candles)"),
            ("twap", f"TWAP ({average} {tf} candles)"),
            ("sar", f"Parabolic SAR {tf}"),
            ("chandelier_long", f"Chandelier long exit {tf}"),
            ("chandelier_short", f"Chandelier short exit {tf}"),
        ]
        levels = [
            (value, label)
            for key, label in sources
            if (value := self._positive(get_indicator_value(td, key))) is not None
        ]
        donchian_high = self._first_positive(td, ("basic_resistance", "donchian_upper"))
        donchian_low = self._first_positive(td, ("basic_support", "donchian_lower"))
        donchian_rows: list[tuple[float, str]] = []
        if donchian_high is not None:
            donchian_rows.append((donchian_high, f"Donchian high ({level} {tf} candles)"))
        if donchian_low is not None:
            donchian_rows.append((donchian_low, f"Donchian low ({level} {tf} candles)"))
        levels[:0] = donchian_rows
        if price is not None and atr is not None:
            levels.append((price + atr, "1x ATR volatility reference for SHORT"))
            if price - atr > 0:
                levels.append((price - atr, "1x ATR volatility reference for LONG"))
        for period, data in (context.market_metrics or {}).items():
            metrics = (data or {}).get("metrics") or {}
            label = str(metrics.get("period") or period)
            unit = "daily" if period not in {name for name, _ in MarketMetricsCalculator.PERIODS} else tf
            for key, word in (("highest_price", "high"), ("lowest_price", "low")):
                value = self._positive(metrics.get(key))
                if value is not None:
                    levels.append((value, f"{label} {word} ({unit} candles)"))
        long_term = context.long_term_data or {}
        for period, value in sorted((long_term.get("sma_values") or {}).items()):
            if (value := self._positive(value)) is not None:
                levels.append((value, f"SMA{period} daily"))
        for key, label in (("daily_ichimoku_conversion", "Ichimoku Tenkan daily"), ("daily_ichimoku_base", "Ichimoku Kijun daily")):
            if (value := self._positive(long_term.get(key))) is not None:
                levels.append((value, label))
        weekly = (context.weekly_macro_indicators or {}).get("weekly_macro_trend") or {}
        if (value := self._positive(weekly.get("sma_200w"))) is not None:
            levels.append((value, "SMA200 weekly"))
        return levels

    def donchian_bounds(self, td: dict[str, Any]) -> tuple[float, float] | None:

        lower = self._first_positive(td, ("basic_support", "donchian_lower"))
        upper = self._first_positive(td, ("basic_resistance", "donchian_upper"))
        if lower is None or upper is None or not 0 < lower < upper:
            return None
        return lower, upper

    def _first_positive(self, td: dict[str, Any], keys: tuple[str, ...]) -> float | None:

        for key in keys:
            value = self._positive(get_indicator_value(td, key))
            if value is not None:
                return value
        return None

    def _distance(self, value: float, price: float | None, atr: float | None) -> str:

        if price is None:
            return ""
        delta = value - price
        text = f" | {self.format_utils.fmt_price(delta, signed=True, grouping=False)}; {delta / price * 100:+.2f}%"
        if atr is not None:
            text += f"; {delta / atr:+.4f} ATR"
        return text

    def _donchian_position(self, td: dict, price: float | None) -> str:

        bounds = self.donchian_bounds(td)
        if price is None or bounds is None:
            return ""
        lower, upper = bounds
        position = (price - lower) / (upper - lower) * 100
        return (
            f"Live price position inside the Donchian channel ({TechnicalCalculator.LEVEL_WINDOW} candles): "
            f"{position:.1f}% (0% = low, 100% = high; not clamped)"
        )

    @staticmethod
    def _finite(value: Any) -> float | None:

        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        return float(value) if math.isfinite(value) else None

    def _positive(self, value: Any) -> float | None:

        value = self._finite(value)
        return value if value is not None and value > 0 else None
