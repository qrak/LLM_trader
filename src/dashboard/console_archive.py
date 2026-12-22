
import re
from pathlib import Path

from .log_redaction import LogRedactor

DEFAULT_ARCHIVE_DAYS = 7
DEFAULT_MAX_LINES_PER_DAY = 10_000
DEFAULT_MAX_FILE_BYTES = 8 * 1024 * 1024
ARCHIVE_SKIP_PREFIXES = (
    "Full prompt content:",
    "Full response content:",
    "RAG ranking",
)
_DAY_FOLDER = re.compile(r"^\d{4}_\d{2}_\d{2}$")
_TAGGED_RECORD = re.compile(
    r"^\[(?P<stamp>[^\]]+)\] \[(?P<level>[A-Z]+)\] (?P<where>\S+) - (?P<message>.*)$"
)
_PLAIN_RECORD = re.compile(r"^\[(?P<stamp>[^\]]+)\] - (?P<message>.*)$")
_MARKET_TAG = re.compile(r"^\[[^\]]+\]\s+")


class ConsoleArchive:
    def __init__(
        self,
        log_dir: str | Path,
        logger_name: str,
        *,
        days: int = DEFAULT_ARCHIVE_DAYS,
        max_lines_per_day: int = DEFAULT_MAX_LINES_PER_DAY,
        max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    ) -> None:
        self.log_dir = Path(log_dir)
        self.logger_name = logger_name
        self.days = days
        self.max_lines_per_day = max_lines_per_day
        self.max_file_bytes = max_file_bytes

    def load(self) -> dict[str, list[str]]:
        root = self.log_dir / self.logger_name
        if not root.is_dir():
            return {}
        day_names = sorted(
            entry.name
            for entry in root.iterdir()
            if entry.is_dir() and _DAY_FOLDER.match(entry.name)
        )
        loaded: dict[str, list[str]] = {}
        for day in day_names[-self.days:]:
            lines = self._read_day(root / day)
            if lines:
                loaded[day] = lines
        return loaded

    def _read_day(self, day_dir: Path) -> list[str]:
        path = self._day_file(day_dir)
        if path is None:
            return []
        try:
            text = self._tail(path)
        except OSError:
            return []
        rendered = [self._render(entry) for entry in self._records(text) if self._kept(entry)]
        return rendered[-self.max_lines_per_day:]

    def _day_file(self, day_dir: Path) -> Path | None:
        exact = day_dir / f"{self.logger_name}.log"
        if exact.is_file():
            return exact
        candidates = sorted(
            candidate
            for candidate in day_dir.glob(f"*{self.logger_name}.log")
            if candidate.name != "errors.log"
        )
        return candidates[0] if candidates else None

    def _tail(self, path: Path) -> str:
        offset = max(0, path.stat().st_size - self.max_file_bytes)
        with path.open("rb") as handle:
            handle.seek(offset)
            raw = handle.read()
        text = raw.decode("utf-8", errors="replace")
        if offset:
            _, _, text = text.partition("\n")
        return text

    @staticmethod
    def _records(text: str) -> list[tuple[str, str, str, str]]:
        entries: list[tuple[str, str, str, str]] = []
        for raw in text.splitlines():
            record = ConsoleArchive._record(raw)
            if record is None:
                if entries:
                    stamp, level, where, message = entries[-1]
                    entries[-1] = (stamp, level, where, f"{message}\n{raw}")
                continue
            entries.append(record)
        return entries

    @staticmethod
    def _record(raw: str) -> tuple[str, str, str, str] | None:
        tagged = _TAGGED_RECORD.match(raw)
        if tagged:
            return (
                tagged["stamp"],
                tagged["level"],
                tagged["where"],
                tagged["message"],
            )
        plain = _PLAIN_RECORD.match(raw)
        if plain:
            return (plain["stamp"], "INFO", "", plain["message"])
        return None

    @staticmethod
    def _kept(entry: tuple[str, str, str, str]) -> bool:
        _, level, _, message = entry
        if level == "DEBUG":
            return False
        return not _MARKET_TAG.sub("", message, count=1).startswith(ARCHIVE_SKIP_PREFIXES)

    def _render(self, entry: tuple[str, str, str, str]) -> str:
        stamp, level, where, message = entry
        parts = stamp.split()
        clock = parts[1] if len(parts) > 1 else stamp
        location = f"{where} - " if where else ""
        return LogRedactor.apply(f"{clock} [{level}] {self.logger_name}: {location}{message}")
