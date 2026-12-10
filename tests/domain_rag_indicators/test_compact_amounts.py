import pytest

from src.utils.format_utils import FormatUtils


@pytest.mark.parametrize(("value", "expected"), [
    (1759216149507.09, "1.76T"), (92647958856.74, "92.65B"), (7082989124.89, "7.08B"),
    (59809032.47, "59.81M"), (999999.5, "999,999.50"), (-2.5e9, "-2.50B"), (None, "N/A"),
    (float("inf"), "N/A"), (float("-inf"), "N/A"), (999999.999, "1.00M"),
    (999999999.9, "1.00B"), (-999999999999.9, "-1.00T"), (999_994_999, "999.99M"),
])
def test_compact_amounts_read_at_a_glance(value, expected):
    assert FormatUtils.compact(value) == expected
