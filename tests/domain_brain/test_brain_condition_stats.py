

from scripts.brain_condition_stats import match_rows, report

QUERY = "BEARISH + Medium ADX Indicators: ADX=26.0 (High ADX) | RSI=45.0 (NEUTRAL) | Vol=LOW | MACD=BEARISH"


def trade(outcome: str, adx: float, rsi: float = 45.0) -> dict:
    return {
        "outcome": outcome,
        "direction": "SHORT",
        "adx_at_entry": adx,
        "rsi_at_entry": rsi,
        "volatility_level": "LOW",
        "macd_signal": "BEARISH",
    }


def row(lines: list[str], condition: str) -> str:
    return next(line for line in lines if line.startswith(condition))


def test_adx_rows_split_by_the_prompt_tolerance_not_by_label():
    experiences = [trade("WIN", 24.0), trade("WIN", 30.0), trade("LOSS", 40.0), trade("LOSS", 64.0)]

    adx = row(match_rows(experiences, QUERY, None, min_n=2), "adx")

    assert "match 100%/2" in adx
    assert "differs   0%/2" in adx
    assert "spread  100 pp" in adx


def test_a_thin_side_is_reported_instead_of_a_spread():
    adx = row(match_rows([trade("WIN", 24.0), trade("LOSS", 64.0)], QUERY, None, min_n=2), "adx")

    assert "(a side has n < 2)" in adx


def test_report_names_the_market_it_compares_against():
    text = report([trade("WIN", 24.0)], QUERY, None, min_n=3)

    assert f"current market: {QUERY}" in text
    assert text.startswith("closed trades: 1")


def test_free_text_context_has_no_comparable_condition():
    assert match_rows([trade("WIN", 24.0)], "why did it lose", None, min_n=1) == [
        "no condition is comparable between the stored trades and the current market"
    ]
