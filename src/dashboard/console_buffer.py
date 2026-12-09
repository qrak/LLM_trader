
import asyncio
from collections import deque
from typing import Any

from src.utils.time_utils import day_stamp


class DayPage:
    __slots__ = ("date_str", "lines")

    def __init__(self, date_str: str, max_lines: int = 10000):

        self.date_str = date_str
        self.lines: deque[str] = deque(maxlen=max_lines)

    def append(self, line: str) -> None:

        self.lines.append(line)


class ConsoleBuffer:
    def __init__(self, max_days: int = 7, max_lines_per_day: int = 10000):
        self.max_days = max_days
        self._max_lines_per_day = max_lines_per_day
        self._days: deque[DayPage] = deque(maxlen=max_days)
        self._lock = asyncio.Lock()

    def _today_str(self) -> str:
        return day_stamp()

    @property
    def today(self) -> str:
        return self._today_str()

    def append(self, line: str) -> None:

        today = self._today_str()
        if not self._days or self._days[-1].date_str != today:
            self._days.append(DayPage(today, self._max_lines_per_day))
        self._days[-1].append(line)

    async def append_async(self, line: str) -> None:

        async with self._lock:
            self.append(line)

    async def consume_queue(self, queue: asyncio.Queue[str | None]) -> None:

        while True:
            line = await queue.get()
            if line is None:
                break
            await self.append_async(line)

    async def seed(self, loaded: dict[str, list[str]]) -> None:

        async with self._lock:
            merged: dict[str, list[str]] = {
                page.date_str: list(page.lines) for page in self._days
            }
            for date_str, lines in loaded.items():
                merged[date_str] = list(lines) + merged.get(date_str, [])
            self._days.clear()
            for date_str in sorted(merged)[-self.max_days:]:
                page = DayPage(date_str, self._max_lines_per_day)
                for line in merged[date_str][-self._max_lines_per_day:]:
                    page.append(line)
                self._days.append(page)

    def days(self) -> list[dict[str, Any]]:
        today = self._today_str()
        rows: list[dict[str, Any]] = []
        for page in reversed(self._days):
            label = "Today" if page.date_str == today else page.date_str.replace("_", "-")
            rows.append({"date": page.date_str, "label": label, "lines": len(page.lines)})
        return rows

    def lines_for(self, date_str: str) -> list[str] | None:
        for page in reversed(self._days):
            if page.date_str == date_str:
                return list(page.lines)
        return None

    def signature(self) -> tuple[str, ...]:
        return tuple(page.date_str for page in self._days)
