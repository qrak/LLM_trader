from __future__ import annotations

import pytest

from src.trading.trading_strategy import TradingStrategy


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [
        (600, "10 minutes ago"),
        (3600, "1.0 hours ago"),
        (41_300, "11.5 hours ago"),
        (86_400, "24.0 hours ago"),
        (171_000, "47.5 hours ago"),
        (172_800, "2.0 days ago"),
        (604_800, "7.0 days ago"),
    ],
)
def test_a_close_age_is_kept_in_hours_for_two_days(seconds, expected):

    assert TradingStrategy._format_age(seconds) == expected
