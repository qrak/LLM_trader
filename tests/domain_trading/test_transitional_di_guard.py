from __future__ import annotations

import pytest

from src.trading.data_models import MarketConditions
from src.trading.guards.configured_symbol import ConfiguredSymbolGuard
from src.trading.guards.max_position_size import MaxPositionSizeGuard
from src.trading.guards.pipeline import GuardPipeline
from src.trading.guards.transitional_di import TransitionalDiGuard
from src.trading.market_conditions_extractor import MarketConditionsExtractor
from src.trading.order_lifecycle import OrderIntent
from tests.conftest import make_config, null_logger

CAPITAL = 10000.0
BNB_PAIR = "BNB/USDT"
THRESHOLDS = {"adx_strong_threshold": 25.0}


def bnb_conditions(**overrides):
    values = {"choppiness": 48.08, "adx": 10.49, "plus_di": 25.93, "minus_di": 18.49}
    values.update(overrides)
    return MarketConditions(**values)


def bnb_intent(signal: str = "SELL", conditions=None, reasoning: str = "") -> OrderIntent:
    direction = "LONG" if signal == "BUY" else "SHORT"
    return OrderIntent(
        order_id="order-bnb",
        signal=signal,
        direction=direction,
        symbol=BNB_PAIR,
        confidence="MEDIUM",
        current_price=467.90,
        stop_loss=470.60,
        take_profit=458.60,
        position_size=0.015,
        reasoning=reasoning,
        market_conditions=conditions or bnb_conditions(),
    )


def guard_config(paper: bool = True):
    return make_config(PAPER_MODE=paper, CRYPTO_PAIR=BNB_PAIR, MAX_POSITION_SIZE=0.10)


def test_bnb_sell_blocks_against_leading_plus_di_with_real_indicator_fields() -> None:
    result = TransitionalDiGuard(lambda: THRESHOLDS).check(
        bnb_intent(reasoning="+DI is below -DI?" ),
        capital=CAPITAL,
        config=guard_config(),
    )

    assert result.passed is False
    assert result.guard_name == "transitional_di"
    assert result.reason == (
        "Paper SELL is against leading +DI (gap 7.44 > 5.00) "
        "in TRANSITIONAL (choppiness 48.08, ADX 10.49 < 25)"
    )
    assert result.metadata == {
        "paper_mode": True,
        "signal": "SELL",
        "choppiness": 48.08,
        "adx": 10.49,
        "plus_di": 25.93,
        "minus_di": 18.49,
        "adx_strong_threshold": 25.0,
        "di_gap": 7.44,
        "dominant_di": "+DI",
        "against_dominant": True,
    }


@pytest.mark.parametrize(
    ("signal", "overrides", "thresholds", "paper", "expected_passed"),
    [
        pytest.param("BUY", {}, THRESHOLDS, True, True, id="buy-with-plus-di"),
        pytest.param("SELL", {"plus_di": 18.49, "minus_di": 25.93}, THRESHOLDS, True, True, id="sell-with-minus-di"),
        pytest.param("BUY", {"plus_di": 18.49, "minus_di": 25.93}, THRESHOLDS, True, False, id="buy-against-minus-di"),
        pytest.param("SELL", {"choppiness": 38.20}, THRESHOLDS, True, False, id="chop-lower-bound-inclusive"),
        pytest.param("SELL", {"choppiness": 61.80}, THRESHOLDS, True, False, id="chop-upper-bound-inclusive"),
        pytest.param("SELL", {"choppiness": 38.19}, THRESHOLDS, True, True, id="chop-below-lower-bound"),
        pytest.param("SELL", {"choppiness": 61.81}, THRESHOLDS, True, True, id="chop-above-upper-bound"),
        pytest.param("SELL", {"adx": 25.0}, THRESHOLDS, True, True, id="adx-at-threshold"),
        pytest.param("SELL", {"adx": 24.99}, THRESHOLDS, True, False, id="adx-below-threshold"),
        pytest.param("SELL", {"adx": 24.999}, THRESHOLDS, True, True, id="adx-rounds-up-to-threshold"),
        pytest.param("SELL", {"plus_di": 25.00, "minus_di": 20.00}, THRESHOLDS, True, True, id="gap-exactly-five"),
        pytest.param("SELL", {"plus_di": 25.01, "minus_di": 20.00}, THRESHOLDS, True, False, id="gap-above-five"),
        pytest.param("SELL", {}, THRESHOLDS, False, True, id="live-mode-passes"),
        pytest.param("HOLD", {}, THRESHOLDS, True, True, id="non-entry-signal-passes"),
        pytest.param("SELL", {}, {"adx_strong_threshold": 10.0}, True, True, id="learned-threshold-below-adx"),
        pytest.param("SELL", {}, {"adx_strong_threshold": 10.5}, True, False, id="learned-threshold-above-adx"),
    ],
)
def test_transitional_di_guard_boundaries_and_modes(
    signal: str,
    overrides: dict,
    thresholds: dict,
    paper: bool,
    expected_passed: bool,
) -> None:
    result = TransitionalDiGuard(lambda: thresholds).check(
        bnb_intent(signal=signal, conditions=bnb_conditions(**overrides)),
        capital=CAPITAL,
        config=guard_config(paper),
    )

    assert result.passed is expected_passed


@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param({"plus_di": None}, id="missing-plus-di"),
        pytest.param({"minus_di": None}, id="missing-minus-di"),
        pytest.param({"adx": None}, id="missing-adx"),
        pytest.param({"choppiness": None}, id="missing-choppiness"),
        pytest.param({"plus_di": float("nan")}, id="nan-plus-di"),
        pytest.param({"minus_di": float("inf")}, id="infinite-minus-di"),
        pytest.param({"adx": "not-a-number"}, id="non-numeric-adx"),
        pytest.param({"choppiness": True}, id="boolean-choppiness"),
    ],
)
def test_transitional_di_guard_passes_when_inputs_are_unavailable(overrides: dict) -> None:
    result = TransitionalDiGuard(lambda: THRESHOLDS).check(
        bnb_intent(conditions=bnb_conditions(**overrides)),
        capital=CAPITAL,
        config=guard_config(),
    )

    assert result.passed is True
    assert result.reason == "DI filter inputs unavailable; entry not blocked"


def test_transitional_di_guard_does_not_parse_reasoning_text() -> None:
    conditions = MarketConditions(choppiness=None, adx=None, plus_di=None, minus_di=None)
    result = TransitionalDiGuard(lambda: THRESHOLDS).check(
        bnb_intent(
            conditions=conditions,
            reasoning="ADX 10.49, choppiness 48.08, +DI 25.93 vs -DI 18.49, HOLD",
        ),
        capital=CAPITAL,
        config=guard_config(),
    )

    assert result.passed is True
    assert result.reason == "DI filter inputs unavailable; entry not blocked"


def test_bnb_sell_blocks_through_extractor_and_guard_pipeline() -> None:
    extraction_input = {
        "analysis": {"trend": {"direction": "BEARISH"}},
        "technical_data": {
            "adx": 10.49,
            "choppiness": 48.08,
            "plus_di": 25.93,
            "minus_di": 18.49,
            "rsi": 59.24,
            "atr": 1.0,
        },
        "current_price": 467.90,
    }
    conditions = MarketConditionsExtractor(null_logger()).extract_market_conditions(
        extraction_input
    )
    pipeline = GuardPipeline(
        [
            ConfiguredSymbolGuard(),
            MaxPositionSizeGuard(),
            TransitionalDiGuard(lambda: THRESHOLDS),
        ]
    )
    config = guard_config()

    assert (conditions.adx, conditions.choppiness) == (10.49, 48.08)
    assert (conditions.plus_di, conditions.minus_di) == (25.93, 18.49)

    results = pipeline.evaluate(
        bnb_intent(conditions=conditions, reasoning="text claims +DI is weaker than -DI"),
        capital=CAPITAL,
        config=config,
    )

    assert [result.guard_name for result in results] == [
        "configured_symbol",
        "max_position_size",
        "transitional_di",
    ]
    assert [result.passed for result in results] == [True, True, False]
    blocked = results[-1]
    assert blocked.metadata["di_gap"] == 7.44
    assert blocked.metadata["dominant_di"] == "+DI"
    assert blocked.metadata["adx_strong_threshold"] == 25.0
    assert blocked.metadata["against_dominant"] is True


def test_sol_long_blocks_through_extractor_and_guard_pipeline() -> None:
    extraction_input = {
        "analysis": {"trend": {"direction": "BEARISH"}},
        "technical_data": {
            "adx": 16.15,
            "choppiness": 53.85,
            "plus_di": 19.61,
            "minus_di": 26.96,
            "rsi": 41.0,
            "atr": 1.0,
        },
        "current_price": 100.0,
    }
    conditions = MarketConditionsExtractor(null_logger()).extract_market_conditions(
        extraction_input
    )
    config = make_config(PAPER_MODE=True, CRYPTO_PAIR="SOL/USDT", MAX_POSITION_SIZE=0.10)
    pipeline = GuardPipeline(
        [ConfiguredSymbolGuard(), MaxPositionSizeGuard(), TransitionalDiGuard(lambda: THRESHOLDS)]
    )
    intent = OrderIntent(
        order_id="order-sol",
        signal="BUY",
        direction="LONG",
        symbol="SOL/USDT",
        confidence="HIGH",
        current_price=100.0,
        stop_loss=95.0,
        take_profit=115.0,
        position_size=0.02,
        reasoning="text claims -DI is weaker than +DI",
        market_conditions=conditions,
    )

    assert (conditions.adx, conditions.choppiness) == (16.15, 53.85)
    assert (conditions.plus_di, conditions.minus_di) == (19.61, 26.96)

    results = pipeline.evaluate(intent, capital=CAPITAL, config=config)

    assert [result.guard_name for result in results] == [
        "configured_symbol",
        "max_position_size",
        "transitional_di",
    ]
    assert [result.passed for result in results] == [True, True, False]
    blocked = results[-1]
    assert blocked.reason == (
        "Paper BUY is against leading -DI (gap 7.35 > 5.00) "
        "in TRANSITIONAL (choppiness 53.85, ADX 16.15 < 25)"
    )
    assert blocked.metadata["di_gap"] == 7.35
    assert blocked.metadata["dominant_di"] == "-DI"
    assert blocked.metadata["against_dominant"] is True


@pytest.mark.parametrize(
    ("technical_data", "signal", "pair"),
    [
        pytest.param(
            {"adx": 10.49, "choppiness": 48.08, "plus_di": 25.93, "minus_di": 18.49},
            "BUY",
            "BNB/USDT",
            id="bnb-buy-with-plus-di",
        ),
        pytest.param(
            {"adx": 16.15, "choppiness": 53.85, "plus_di": 19.61, "minus_di": 26.96},
            "SELL",
            "SOL/USDT",
            id="sol-sell-with-minus-di",
        ),
    ],
)
def test_aligned_entries_pass_through_extractor_and_guard_pipeline(
    technical_data: dict,
    signal: str,
    pair: str,
) -> None:
    conditions = MarketConditionsExtractor(null_logger()).extract_market_conditions(
        {
            "analysis": {"trend": {"direction": "BEARISH"}},
            "technical_data": technical_data,
            "current_price": 100.0,
        }
    )
    config = make_config(PAPER_MODE=True, CRYPTO_PAIR=pair, MAX_POSITION_SIZE=0.10)
    pipeline = GuardPipeline(
        [ConfiguredSymbolGuard(), MaxPositionSizeGuard(), TransitionalDiGuard(lambda: THRESHOLDS)]
    )
    intent = OrderIntent(
        order_id=f"order-{pair}",
        signal=signal,
        direction="LONG" if signal == "BUY" else "SHORT",
        symbol=pair,
        confidence="MEDIUM",
        current_price=100.0,
        stop_loss=95.0,
        take_profit=115.0,
        position_size=0.02,
        market_conditions=conditions,
    )

    results = pipeline.evaluate(intent, capital=CAPITAL, config=config)

    assert [result.guard_name for result in results] == [
        "configured_symbol",
        "max_position_size",
        "transitional_di",
    ]
    assert all(result.passed for result in results)
    assert results[-1].metadata["against_dominant"] is False
