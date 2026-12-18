
import math
from typing import TYPE_CHECKING, Any

from src.utils.data_utils import get_indicator_value

from ..market_metrics_calculator import MarketMetricsCalculator
from ..technical_calculator import TechnicalCalculator

if TYPE_CHECKING:
    from src.utils.format_utils import FormatUtils


class PriceLevelLadderFormatter:
    NEXT_CANDLE = "next-candle pivot"

    def __init__(self, format_utils: "FormatUtils") -> None:

        self.format_utils = format_utils

    def format_ladder(self, context: Any, timeframe: str) -> str:

        price = self._positive(context.current_price)
        td = context.technical_data or {}
        atr = self._positive(get_indicator_value(td, "atr"))
        grouped = self.grouped_levels(context, timeframe)
        if not grouped and price is None:
            return ""
        ordered = sorted(grouped, key=lambda k: grouped[k][0], reverse=True)
        lines = [f"### Price Level Ladder (highest first; distance = level minus live price{'' if price else ', live price unavailable'})"]
        live_written = price is None
        for key in ordered:
            value, rows = grouped[key]
            if not live_written and price is not None and value < price:
                lines.append(f">>> live price {self.format_utils.fmt(price)} <<<")
                live_written = True
            lines.append(f"{key} | {'; '.join(rows)}{self._distance(value, price, atr)}")
        if not live_written:
            lines.append(f">>> live price {self.format_utils.fmt(price)} <<<")
        position = self._donchian_position(td, price)
        if position:
            lines.append(position)
        missing = [
            side for side, key in (("support", "retested_support"), ("resistance", "retested_resistance"))
            if self._positive(get_indicator_value(td, key)) is None
        ]
        if missing:
            lines.append(f"Retested S/R ({TechnicalCalculator.RETEST_WINDOW} bars): no {' or '.join(missing)} level this cycle")
        return "\n".join(lines)

    def grouped_levels(self, context: Any, timeframe: str) -> dict[str, tuple[float, list[str]]]:

        td = context.technical_data or {}
        price = self._positive(context.current_price)
        atr = self._positive(get_indicator_value(td, "atr"))
        grouped: dict[str, tuple[float, list[str]]] = {}
        for value, source in self._collect(context, timeframe, price, atr):
            key = self.format_utils.fmt(value)
            if key not in grouped:
                grouped[key] = (value, [])
            grouped[key][1].append(source)
        return grouped

    def _collect(self, context: Any, timeframe: str, price: float | None, atr: float | None) -> list[tuple[float, str]]:

        td = context.technical_data or {}
        tf = timeframe
        level = TechnicalCalculator.LEVEL_WINDOW
        average = TechnicalCalculator.PRICE_AVERAGE_WINDOW
        sources = [
            ("basic_resistance", f"Donchian high ({level} {tf} candles)"),
            ("basic_support", f"Donchian low ({level} {tf} candles)"),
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
        if price is not None and atr is not None:
            levels.append((price + atr, "1x ATR SL floor for SHORT (closest allowed SHORT stop)"))
            if price - atr > 0:
                levels.append((price - atr, "1x ATR SL floor for LONG (closest allowed LONG stop)"))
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

    def _distance(self, value: float, price: float | None, atr: float | None) -> str:

        if price is None:
            return ""
        delta = value - price
        text = f" | {delta:+.2f}; {delta / price * 100:+.2f}%"
        if atr is not None:
            text += f"; {delta / atr:+.2f} ATR"
        return text

    def _donchian_position(self, td: dict, price: float | None) -> str:

        lower = self._finite(get_indicator_value(td, "donchian_lower"))
        upper = self._finite(get_indicator_value(td, "donchian_upper"))
        if price is None or lower is None or upper is None or not 0 < lower < upper:
            return ""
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
