
import re
from unittest.mock import MagicMock

import numpy as np

from src.analyzer.analysis_context import AnalysisContext
from src.analyzer.formatters import (
    LongTermFormatter,
    MarketFormatter,
    MarketOverviewFormatter,
    OhlcvTableFormatter,
    PriceLevelLadderFormatter,
    TechnicalFormatter,
)
from src.analyzer.market_metrics_calculator import MarketMetricsCalculator
from src.analyzer.prompts.prompt_builder import PromptBuilder
from src.analyzer.prompts.template_manager import TemplateManager
from src.analyzer.technical_calculator import TechnicalCalculator
from src.utils.format_utils import FormatUtils
from src.utils.timeframe_validator import TimeframeValidator
from tests.conftest import make_config, null_logger

PRICE = re.compile(r"(?<![\d.])\d{4,}\.\d{2}(?!\d)")


def market_context() -> AnalysisContext:
    rng = np.random.default_rng(7)
    closes = 50000 + np.cumsum(rng.normal(0, 300, 400))
    opens = np.concatenate(([closes[0]], closes[:-1]))
    highs = np.maximum(opens, closes) + rng.uniform(10, 400, 400)
    lows = np.minimum(opens, closes) - rng.uniform(10, 400, 400)
    stamps = 1_700_000_000_000 + np.arange(400) * 14_400_000
    ohlcv = np.column_stack((stamps, opens, highs, lows, closes, rng.uniform(500, 3000, 400)))
    logger = null_logger()
    history = TechnicalCalculator(logger, FormatUtils()).get_indicators(ohlcv)
    data = {key: float(values[-1]) for key, values in history.items() if isinstance(values, np.ndarray) and values.ndim == 1 and np.isfinite(values[-1])}
    context = AnalysisContext(
        symbol="BTC/USDC", timeframe="4h", ohlcv_candles=ohlcv, current_price=float(closes[-1]) + 37.0,
        technical_data=data, technical_history=history,
        long_term_data={"sma_values": {50: 61234.56, 200: 63456.78}, "daily_rsi": 34.64},
        weekly_macro_indicators={"weekly_macro_trend": {"sma_200w": 58765.43, "distance_from_200w_sma_pct": -3.2}},
    )
    MarketMetricsCalculator(logger).update_period_metrics(context)
    return context


def builder() -> PromptBuilder:
    config = make_config(TIMEFRAME="4h")
    utils = FormatUtils()
    overview = MarketOverviewFormatter(null_logger(), utils)
    long_term = LongTermFormatter(null_logger(), utils)
    return PromptBuilder(
        "4h", null_logger(), config, utils, overview, long_term,
        TechnicalFormatter(MagicMock(), null_logger(), utils),
        MarketFormatter(null_logger(), utils, config, MagicMock(), overview, long_term),
        OhlcvTableFormatter(utils),
        timeframe_validator=TimeframeValidator,
        template_manager=TemplateManager(config, null_logger(), TimeframeValidator),
        level_ladder_formatter=PriceLevelLadderFormatter(utils),
    )


def test_each_price_appears_once_in_market_data():
    context = market_context()
    text = builder().build_market_data(context, None)
    ladder = text[text.index("### Price Level Ladder"):text.index("### Windows")]
    candle = text[text.index("### Last Closed Candle"):text.index("### Regime Inputs")]
    patterns = text[text.index("### Detected Patterns"):] if "### Detected Patterns" in text else ""
    rest = text.replace(ladder, "").replace(candle, "").replace(patterns, "")

    ladder_prices = [p for p in PRICE.findall(ladder) if f"{p} |" in ladder]
    assert len(ladder_prices) == len(set(ladder_prices))
    assert not [p for p in PRICE.findall(rest) if p in ladder_prices]
    assert "### Levels" not in text and "over 12 bars" not in text and "## Period Metrics" not in text


def test_every_price_level_from_the_calculator_reaches_the_ladder():
    context = market_context()
    utils = FormatUtils()
    ladder = PriceLevelLadderFormatter(utils).format_ladder(context, "4h")
    for key in ("basic_support", "basic_resistance", "pivot_s1", "pivot_r1", "sma_20", "bb_upper", "vwap", "sar"):
        assert f"{utils.fmt(context.technical_data[key])} |" in ladder, key
    for data in context.market_metrics.values():
        assert f"{utils.fmt(data['metrics']['highest_price'])} |" in ladder
    assert "61234.56 | SMA50 daily" in ladder and "58765.43 | SMA200 weekly" in ladder


def test_market_data_keeps_one_section_order():
    text = builder().build_market_data(market_context(), {"rsi": 50.0})
    order = ["### Last Closed Candle", "### Regime Inputs", "### Indicators", "### Price Level Ladder", "### Windows", "### Higher Timeframe"]
    positions = [text.index(name) for name in order]
    assert positions == sorted(positions)
    assert "RSI(14) daily: 34.64 | zone neutral" in text


def test_market_data_prints_boundary_eligibility_for_both_sides_with_the_adx_threshold():
    context = market_context()
    text = builder().build_market_data(context, None, adx_strong_threshold=20.0)
    ladder = text[text.index("### Price Level Ladder"):text.index("### Windows")]

    assert "ADX_STRONG 20" in ladder
    assert "LONG boundary fade:" in ladder
    assert "SHORT boundary fade:" in ladder
