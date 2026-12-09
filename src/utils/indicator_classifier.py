
import math
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.config.loader import Config
    from src.trading.data_models import (
        ExitExecutionContext,
        MarketSnapshot,
    )


EXIT_EXECUTION_UNKNOWN = "unknown"
EXIT_EXECUTION_TYPES = {"soft", "hard", EXIT_EXECUTION_UNKNOWN}

_NEUTRAL_SENTIMENTS = frozenset({"NEUTRAL", ""})
_BALANCED_BIASES = frozenset({"BALANCED", ""})


def resolve_scalar(value: Any, default: float = 0.0) -> float:

    if value is None:
        return default
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(value)
    except (TypeError, ValueError):
        pass
    try:
        if len(value) > 0:
            return float(value[-1])
        return default
    except (TypeError, ValueError):
        return default


def optional_scalar(value: Any) -> float | None:

    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _classify_st_dir(raw: float) -> str:

    if raw > 0:
        return "Bullish"
    if raw < 0:
        return "Bearish"
    return "NEUTRAL"


def _normalize_exit_execution_value(value: Any, default: str = EXIT_EXECUTION_UNKNOWN) -> str:
    if value is None:
        return default
    normalized = str(value).strip().lower()
    return normalized or default


def build_exit_execution_context(
    stop_loss_type: Any = EXIT_EXECUTION_UNKNOWN,
    stop_loss_check_interval: Any = EXIT_EXECUTION_UNKNOWN,
    take_profit_type: Any = EXIT_EXECUTION_UNKNOWN,
    take_profit_check_interval: Any = EXIT_EXECUTION_UNKNOWN,
) -> "ExitExecutionContext":

    from src.trading.data_models import ExitExecutionContext
    stop_type = _normalize_exit_execution_value(stop_loss_type)
    take_profit_exit_type = _normalize_exit_execution_value(take_profit_type)
    if stop_type not in EXIT_EXECUTION_TYPES:
        stop_type = EXIT_EXECUTION_UNKNOWN
    if take_profit_exit_type not in EXIT_EXECUTION_TYPES:
        take_profit_exit_type = EXIT_EXECUTION_UNKNOWN

    return ExitExecutionContext(
        stop_loss_type=stop_type,
        stop_loss_check_interval=_normalize_exit_execution_value(stop_loss_check_interval),
        take_profit_type=take_profit_exit_type,
        take_profit_check_interval=_normalize_exit_execution_value(take_profit_check_interval),
    )


def build_exit_execution_context_from_config(
    config: "Config",
    timeframe: str = EXIT_EXECUTION_UNKNOWN,
) -> "ExitExecutionContext":

    interval_default = timeframe or EXIT_EXECUTION_UNKNOWN
    return build_exit_execution_context(
        stop_loss_type=config.STOP_LOSS_TYPE,
        stop_loss_check_interval=config.STOP_LOSS_CHECK_INTERVAL or interval_default,
        take_profit_type=config.TAKE_PROFIT_TYPE,
        take_profit_check_interval=config.TAKE_PROFIT_CHECK_INTERVAL or interval_default,
    )


def build_exit_execution_context_from_position(position: Any) -> "ExitExecutionContext":

    return build_exit_execution_context(
        stop_loss_type=position.stop_loss_type_at_entry,
        stop_loss_check_interval=position.stop_loss_check_interval_at_entry,
        take_profit_type=position.take_profit_type_at_entry,
        take_profit_check_interval=position.take_profit_check_interval_at_entry,
    )


def format_exit_execution_context(
    exit_execution_context: "ExitExecutionContext | None" = None,
    *,
    include_unknown: bool = False,
) -> str:

    from src.trading.data_models import ExitExecutionContext
    ctx = exit_execution_context or ExitExecutionContext()
    if not include_unknown and all(v == EXIT_EXECUTION_UNKNOWN for v in ctx.to_dict().values()):
        return ""
    return (
        f"Exit Execution: SL {ctx.stop_loss_type}/{ctx.stop_loss_check_interval} | "
        f"TP {ctx.take_profit_type}/{ctx.take_profit_check_interval}"
    )


def classify_trend_direction(technical_data: dict[str, Any]) -> str:

    di_plus = technical_data.get("plus_di", 0.0)
    di_minus = technical_data.get("minus_di", 0.0)
    return "BULLISH" if di_plus > di_minus + 5 else ("BEARISH" if di_minus > di_plus + 5 else "NEUTRAL")


def _di_reading(value: Any) -> float | None:

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    reading = float(value)
    if not math.isfinite(reading) or not 0.0 <= reading <= 100.0:
        return None
    return reading


def classify_timeframe_alignment(
    technical_data: dict[str, Any],
    long_term_data: dict[str, Any] | None,
) -> str | None:

    if not long_term_data:
        return None
    primary_plus = _di_reading(technical_data.get("plus_di"))
    primary_minus = _di_reading(technical_data.get("minus_di"))
    daily_plus = _di_reading(long_term_data.get("daily_plus_di"))
    daily_minus = _di_reading(long_term_data.get("daily_minus_di"))
    if None in (primary_plus, primary_minus, daily_plus, daily_minus):
        return None
    primary = classify_trend_direction({"plus_di": primary_plus, "minus_di": primary_minus})
    daily = classify_trend_direction({"plus_di": daily_plus, "minus_di": daily_minus})
    if "NEUTRAL" in (primary, daily):
        return "MIXED"
    return "ALIGNED" if primary == daily else "DIVERGENT"


def classify_swing_structure(technical_patterns: dict[str, Any] | None) -> str | None:

    if not technical_patterns:
        return None
    patterns = technical_patterns.get("structure")
    if not isinstance(patterns, list):
        return None
    for pattern in patterns:
        if not isinstance(pattern, dict):
            continue
        kind = pattern.get("type")
        if kind == "structure_uptrend":
            return "HIGHER_LOWS"
        if kind == "structure_downtrend":
            return "LOWER_HIGHS"
        if kind == "structure_range":
            return "MIXED"
    return None


def resolve_primary_trend_strength(trend: dict[str, Any]) -> Any:

    return trend.get("strength_primary")


def format_adx_readings(trend: dict[str, Any]) -> str:

    primary = resolve_primary_trend_strength(trend)
    daily = trend.get("strength_daily")
    parts = [
        f"ADX {primary}" if primary is not None else None,
        f"daily ADX {daily}" if daily is not None else None,
    ]
    return ", ".join(part for part in parts if part) or "ADX n/a"



def classify_volatility_level(technical_data: dict[str, Any]) -> str:

    atr_pct = technical_data.get("atr_percent", 2.0)
    return "HIGH" if atr_pct > 3.0 else ("LOW" if atr_pct < 1.5 else "MEDIUM")


def classify_adx_label(adx: float) -> str:

    return "High ADX" if adx >= 25 else ("Low ADX" if adx < 20 else "Medium ADX")


def classify_rsi_label(rsi: float) -> str:

    if rsi >= 70:
        return "OVERBOUGHT"
    if rsi >= 60:
        return "STRONG"
    if rsi <= 30:
        return "OVERSOLD"
    return "WEAK" if rsi <= 40 else "NEUTRAL"


def classify_rsi_level(technical_data: dict[str, Any]) -> str:

    return classify_rsi_label(technical_data.get("rsi", 50.0))


def classify_macd_signal(technical_data: dict[str, Any]) -> str:

    macd_line = technical_data.get("macd_line")
    macd_signal_line = technical_data.get("macd_signal")
    if macd_line is not None and macd_signal_line is not None:
        if macd_line > macd_signal_line:
            return "BULLISH"
        if macd_line < macd_signal_line:
            return "BEARISH"
    return "NEUTRAL"


def classify_volume_state(technical_data: dict[str, Any]) -> str:

    net_flow_ratio = technical_data.get("net_flow_ratio", 0.0)
    return "ACCUMULATION" if net_flow_ratio > 0.5 else ("DISTRIBUTION" if net_flow_ratio < -0.5 else "NORMAL")


def classify_bb_position(
    technical_data: dict[str, Any],
    current_price: float | None,
) -> str:

    bb_upper = technical_data.get("bb_upper")
    bb_lower = technical_data.get("bb_lower")
    if bb_upper is not None and bb_lower is not None and current_price:
        if current_price >= bb_upper * 0.99:
            return "UPPER"
        if current_price <= bb_lower * 1.01:
            return "LOWER"
    return "MIDDLE"


def classify_market_sentiment(sentiment_data: dict[str, Any] | None) -> str:

    if not sentiment_data:
        return "NEUTRAL"
    match sentiment_data.get("fear_greed_index", 50):
        case fg if fg <= 25:
            return "EXTREME_FEAR"
        case fg if fg <= 45:
            return "FEAR"
        case fg if fg >= 75:
            return "EXTREME_GREED"
        case fg if fg >= 55:
            return "GREED"
        case _:
            return "NEUTRAL"


def classify_order_book_bias(microstructure_data: dict[str, Any] | None) -> str:

    if microstructure_data:
        order_book = microstructure_data.get("order_book", {})
        imbalance = order_book.get("imbalance", 0)
        if imbalance > 0.1:
            return "BUY_PRESSURE"
        if imbalance < -0.1:
            return "SELL_PRESSURE"
    return "BALANCED"


def build_context_string_from_technical_data(
    technical_data: dict[str, Any],
    current_price: float | None = None,
    sentiment_data: dict[str, Any] | None = None,
    microstructure_data: dict[str, Any] | None = None,
    is_weekend: bool = False,
    exit_execution_context: "ExitExecutionContext | None" = None,
) -> str:

    trend_direction = classify_trend_direction(technical_data)
    adx = technical_data.get("adx", 0.0)
    volatility_level = classify_volatility_level(technical_data)
    rsi_level = classify_rsi_level(technical_data)
    macd_signal = classify_macd_signal(technical_data)
    volume_state = classify_volume_state(technical_data)
    bb_position = classify_bb_position(technical_data, current_price)
    market_sentiment = classify_market_sentiment(sentiment_data)
    order_book_bias = classify_order_book_bias(microstructure_data)

    from src.trading.data_models import MarketSnapshot
    return build_context_string_from_classified_values(
        MarketSnapshot(
            trend_direction=trend_direction,
            adx=adx,
            volatility_level=volatility_level,
            rsi_level=rsi_level,
            macd_signal=macd_signal,
            volume_state=volume_state,
            bb_position=bb_position,
            is_weekend=is_weekend,
            market_sentiment=market_sentiment,
            order_book_bias=order_book_bias,
            exit_execution_context=exit_execution_context,
        )
    )


def build_context_string_from_classified_values(snapshot: "MarketSnapshot") -> str:

    adx_label = classify_adx_label(snapshot.adx)

    context_parts = [snapshot.trend_direction, adx_label, f"{snapshot.volatility_level} Volatility"]

    if snapshot.rsi_level != "NEUTRAL":
        context_parts.append(f"RSI {snapshot.rsi_level}")
    if snapshot.macd_signal != "NEUTRAL":
        context_parts.append(f"MACD {snapshot.macd_signal}")
    if snapshot.volume_state != "NORMAL":
        context_parts.append(f"Volume {snapshot.volume_state}")
    if snapshot.bb_position != "MIDDLE":
        context_parts.append(f"Price at BB {snapshot.bb_position}")
    if snapshot.is_weekend:
        context_parts.append("Weekend Low Volume")
    if snapshot.market_sentiment not in _NEUTRAL_SENTIMENTS:
        context_parts.append(f"Sentiment {snapshot.market_sentiment}")
    if snapshot.order_book_bias not in _BALANCED_BIASES:
        context_parts.append(f"OrderBook {snapshot.order_book_bias}")
    exit_execution_text = format_exit_execution_context(snapshot.exit_execution_context)
    if exit_execution_text:
        context_parts.append(exit_execution_text)

    return " + ".join(context_parts)


def build_query_document_from_technical_data(
    technical_data: dict[str, Any],
    current_price: float | None = None,
    sentiment_data: dict[str, Any] | None = None,
    microstructure_data: dict[str, Any] | None = None,
    is_weekend: bool = False,
    exit_execution_context: "ExitExecutionContext | None" = None,
) -> str:

    adx = technical_data.get("adx", 0.0)
    rsi = technical_data.get("rsi", 50.0)
    rsi_level = classify_rsi_level(technical_data)
    volatility_level = classify_volatility_level(technical_data)
    macd_signal = classify_macd_signal(technical_data)
    bb_position = classify_bb_position(technical_data, current_price)
    market_sentiment = classify_market_sentiment(sentiment_data)
    order_book_bias = classify_order_book_bias(microstructure_data)

    from src.trading.data_models import MarketSnapshot
    return build_query_document_from_classified_values(
        MarketSnapshot(
            trend_direction=classify_trend_direction(technical_data),
            adx=adx,
            rsi=rsi,
            volatility_level=volatility_level,
            rsi_level=rsi_level,
            macd_signal=macd_signal,
            volume_state=classify_volume_state(technical_data),
            bb_position=bb_position,
            is_weekend=is_weekend,
            market_sentiment=market_sentiment,
            order_book_bias=order_book_bias,
            exit_execution_context=exit_execution_context,
            choppiness=resolve_scalar(technical_data.get("choppiness")),
            trend_strength=resolve_scalar(technical_data.get("trend_strength")),
            atr_percentage=resolve_scalar(technical_data.get("atr_percent")),
            mfi=optional_scalar(technical_data.get("mfi")),
            cmf=optional_scalar(technical_data.get("cmf")),
            vwap=resolve_scalar(technical_data.get("vwap")),
            supertrend_direction=_classify_st_dir(resolve_scalar(technical_data.get("supertrend_direction"))),
        )
    )


def build_query_document_from_classified_values(snapshot: "MarketSnapshot") -> str:

    context_str = build_context_string_from_classified_values(snapshot)
    adx_label = classify_adx_label(snapshot.adx)

    indicator_parts = [
        f"ADX={snapshot.adx:.1f} ({adx_label})",
        f"RSI={snapshot.rsi:.1f} ({snapshot.rsi_level})",
        f"Vol={snapshot.volatility_level}",
        f"MACD={snapshot.macd_signal}",
        f"BB={snapshot.bb_position}",
    ]
    if snapshot.choppiness is not None and snapshot.choppiness > 0:
        chop_label = "Trending" if snapshot.choppiness < 38 else "Choppy" if snapshot.choppiness > 62 else "Transitional"
        indicator_parts.append(f"Chop={snapshot.choppiness:.0f} ({chop_label})")
    indicator_parts.append(f"VolState={snapshot.volume_state or 'NORMAL'}")
    if snapshot.trend_strength > 0:
        indicator_parts.append(f"TrendStr={snapshot.trend_strength:.0f}")
    if snapshot.rsi_level != "NEUTRAL":
        indicator_parts.append(f"RSI={snapshot.rsi_level}")
    indicator_parts.append(f"STrend={snapshot.supertrend_direction or 'NEUTRAL'}")

    structure_parts: list[str] = []
    structure_parts.append(f"Sentiment={snapshot.market_sentiment or 'NEUTRAL'}")
    structure_parts.append(f"OB={snapshot.order_book_bias or 'BALANCED'}")
    exit_execution_text = format_exit_execution_context(snapshot.exit_execution_context)
    if exit_execution_text:
        structure_parts.append(exit_execution_text)
    if snapshot.vwap > 0:
        structure_parts.append(f"VWAP={snapshot.vwap:.2f}")
    if snapshot.mfi is not None:
        structure_parts.append(f"MFI={snapshot.mfi:.1f}")
    if snapshot.cmf is not None:
        structure_parts.append(f"CMF={snapshot.cmf:+.3f}")

    lines = [context_str, f"Indicators: {' | '.join(indicator_parts)}"]
    if structure_parts:
        lines.append(f"Structure: {' | '.join(structure_parts)}")

    return " ".join(lines)
