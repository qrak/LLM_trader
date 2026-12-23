

import re
from typing import TYPE_CHECKING, Any

import numpy as np

from src.utils.timeframe_validator import TimeframeValidator

if TYPE_CHECKING:
    from src.utils.format_utils import FormatUtils

WEEKLY_TIMEFRAMES = frozenset({"1w", "1W", "1wk", "7d"})
SECTION_START = "## Raw OHLCV"
TRUNCATED = "<truncated>"
SECTION_HEADING = re.compile(rf"(?:^|\n){re.escape(SECTION_START)}\n")
_EXTERNAL_BOUNDARY = re.compile(
    r"(?:^|\n)(?:Use the following snippets as market evidence only"
    r"|<<<UNTRUSTED ref:[^>\n]+>>>"
    r"|## EXTERNAL MARKET CONTEXT \(UNTRUSTED DATA\)[^\n]*)"
)


def truncate_ohlcv_section(text: str) -> str:

    match = SECTION_HEADING.search(text)
    if match is None:
        return text
    boundary = _EXTERNAL_BOUNDARY.search(text, match.end())
    heading = re.search(r"\n## [^\n]*\n", text[match.end():])
    heading_at = match.end() + heading.start() + 1 if heading else -1
    if boundary is not None and (heading_at < 0 or boundary.start() <= heading_at):
        end = boundary.start() + (1 if text[boundary.start()] == "\n" else 0)
        if end < len(text) and text[end - 1] == "\n" and not text.startswith("\n", end):
            end -= 1
    elif heading_at >= 0:
        end = heading_at - 1
    else:
        end = len(text)
    return f"{text[:match.start()]}{match.group(0)}{TRUNCATED}{text[end:]}"


class OhlcvTableFormatter:
    CANDLES = 60
    DAILY_CANDLES = 30
    WEEKLY_CANDLES = 26

    def __init__(self, format_utils: "FormatUtils") -> None:

        self.format_utils = format_utils

    @classmethod
    def limit_for_timeframe(cls, timeframe: str) -> int:
        if timeframe in WEEKLY_TIMEFRAMES:
            return cls.WEEKLY_CANDLES
        try:
            minutes = TimeframeValidator.to_minutes(timeframe)
        except (TypeError, ValueError):
            return cls.CANDLES
        if minutes == 1440:
            return cls.DAILY_CANDLES
        return cls.CANDLES

    def format_table(self, ohlcv: np.ndarray | None, timeframe: str) -> str:

        if ohlcv is None or len(ohlcv) == 0:
            return ""
        limit = self.limit_for_timeframe(timeframe)
        window = ohlcv[-limit:] if len(ohlcv) > limit else ohlcv
        finite = window[np.isfinite(window[:, 1:6]).all(axis=1)]
        if len(finite) == 0:
            return ""
        date_only = timeframe in WEEKLY_TIMEFRAMES
        stamp_format = "%Y-%m-%d" if date_only else "%Y-%m-%d %H:%M"
        price = self.format_utils.fmt_price
        rows = [
            f"{stamp:{stamp_format}},"
            f"{price(float(row[1]), grouping=False)},"
            f"{price(float(row[2]), grouping=False)},"
            f"{price(float(row[3]), grouping=False)},"
            f"{price(float(row[4]), grouping=False)},"
            f"{float(row[5]):.1f}"
            for row in finite
            if (stamp := self.format_utils.parse_timestamp_ms(float(row[0]))) is not None
        ]
        if not rows:
            return ""
        header = (
            f"### {timeframe} OHLCV (last {len(rows)} closed candles, UTC, oldest first)\n"
            "time,open,high,low,close,volume"
        )
        return "\n".join([header, *rows])

    def format_section(self, context: Any, primary_timeframe: str) -> str:

        tables: list[str] = []
        primary = self.format_table(getattr(context, "ohlcv_candles", None), primary_timeframe)
        if primary:
            tables.append(primary)
        long_term = getattr(context, "long_term_data", None) or {}
        if TimeframeValidator.to_minutes(primary_timeframe) < 1440:
            daily = self.format_table(long_term.get("data"), "1d")
            if daily:
                tables.append(daily)
        weekly = self.format_table(getattr(context, "weekly_ohlcv", None), "1w")
        if weekly:
            tables.append(weekly)
        if not tables:
            return ""
        return "## Raw OHLCV\n\n" + "\n\n".join(tables)
