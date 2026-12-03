

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from src.logger.logger import Logger

KEEP_MONTHS = 3


class NewsArchive:
    def __init__(self, archive_dir: str | Path, logger: Logger) -> None:
        self.archive_dir = Path(archive_dir)
        self.logger = logger

    def append(self, articles: list[dict[str, Any]]) -> int:

        if not articles:
            return 0
        try:
            self.archive_dir.mkdir(parents=True, exist_ok=True)
            path = self.archive_dir / f"{datetime.now(timezone.utc):%Y-%m}.jsonl"
            known = self._known_ids(path)
            fresh = []
            for article in articles:
                record = self._record(article)
                if record["id"] and record["id"] not in known:
                    known.add(record["id"])
                    fresh.append(record)
            if not fresh:
                return 0
            with path.open("a", encoding="utf-8") as handle:
                for record in fresh:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            self._prune()
            return len(fresh)
        except OSError as error:
            self.logger.warning("News archive write failed (%s)", error)
            return 0

    @staticmethod
    def _record(article: dict[str, Any]) -> dict[str, Any]:

        source = article.get("source_info")
        return {
            "id": str(article.get("id") or article.get("url") or ""),
            "title": article.get("title", ""),
            "url": article.get("url", ""),
            "source": source.get("name") if isinstance(source, dict) else str(source or ""),
            "published_on": article.get("published_on"),
            "coins": article.get("detected_coins") or [],
        }

    @staticmethod
    def _known_ids(path: Path) -> set[str]:

        if not path.is_file():
            return set()
        ids: set[str] = set()
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    ids.add(str(json.loads(line).get("id")))
                except (json.JSONDecodeError, AttributeError):
                    continue
        return ids

    def _prune(self) -> None:

        oldest = datetime.now(timezone.utc).replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        for _ in range(KEEP_MONTHS):
            oldest = (oldest - timedelta(days=1)).replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        for path in self.archive_dir.glob("*.jsonl"):
            try:
                stamp = datetime.strptime(path.stem, "%Y-%m").replace(tzinfo=timezone.utc)
            except ValueError:
                continue
            if stamp < oldest:
                path.unlink(missing_ok=True)
