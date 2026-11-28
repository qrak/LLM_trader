

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

CYCLES = REPO_ROOT / "data" / "trading" / "metrics" / "cycles.jsonl"
ARCHIVE = REPO_ROOT / "data" / "news_archive"
POOL_WINDOW = timedelta(hours=6)


def load_cycles(path: Path) -> list[dict[str, Any]]:

    if not path.is_file():
        raise FileNotFoundError(f"cycle journal not found: {path}")
    records = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def parse_stamp(value: Any) -> datetime | None:

    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(float(value), tz=timezone.utc)
    if isinstance(value, str) and value:
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
    return None


def load_archive(directory: Path) -> list[dict[str, Any]]:

    entries = []
    for path in sorted(directory.glob("*.jsonl")):
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    entries.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return entries


def pick_cycle(records: list[dict[str, Any]], at: str) -> dict[str, Any] | None:

    target = parse_stamp(at)
    if target is None:
        raise ValueError(f"cannot parse --at as a timestamp: {at!r}")
    earlier = [record for record in records if (parse_stamp(record.get("ts")) or target) <= target]
    return max(earlier, key=lambda record: parse_stamp(record.get("ts")) or target) if earlier else None


def render(cycle: dict[str, Any], archive: list[dict[str, Any]]) -> str:

    stamp = parse_stamp(cycle.get("ts"))
    news = cycle.get("news") or {}
    articles = news.get("articles") or []
    by_url = {entry.get("url"): entry for entry in archive}
    lines = [f"cycle: {stamp.isoformat() if stamp else '?'}"]
    lines.append(f"query: {news.get('query') or '-'}")
    lines.append(f"rendered into the prompt ({len(articles)}):")
    rendered_urls = set()
    for article in articles:
        url = article.get("url", "")
        rendered_urls.add(url)
        entry = by_url.get(url, {})
        published = parse_stamp(entry.get("published_on"))
        lines.append(
            f"  - [{entry.get('source') or '?'} {published:%m-%d %H:%M}] {article.get('title')}\n"
            f"    {url}"
            if published
            else f"  - [{entry.get('source') or '?'}] {article.get('title')}\n    {url}"
        )
    if stamp is not None:
        pool = [
            entry
            for entry in archive
            if entry.get("url") not in rendered_urls
            and (published := parse_stamp(entry.get("published_on"))) is not None
            and stamp - POOL_WINDOW <= published <= stamp
        ]
        if pool:
            lines.append(f"fetched but not rendered in the {POOL_WINDOW} before the cycle ({len(pool)}):")
            for entry in sorted(pool, key=lambda item: parse_stamp(item.get("published_on")) or stamp):
                lines.append(f"  - [{entry.get('source') or '?'}] {entry.get('title')}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:

    parser = argparse.ArgumentParser(description="News evidence for a closed trade or a cycle")
    parser.add_argument("--at", default="", help="entry timestamp (ISO); default: the last cycle")
    parser.add_argument("--cycles", default=str(CYCLES), help="cycle journal path")
    parser.add_argument("--archive", default=str(ARCHIVE), help="news archive directory")
    args = parser.parse_args(argv)

    try:
        records = load_cycles(Path(args.cycles))
    except FileNotFoundError as error:
        print(error, file=sys.stderr)
        return 1
    if not records:
        print("cycle journal is empty", file=sys.stderr)
        return 1

    if args.at:
        try:
            cycle = pick_cycle(records, args.at)
        except ValueError as error:
            print(error, file=sys.stderr)
            return 1
    else:
        cycle = records[-1]
    if cycle is None:
        print("no cycle at or before that timestamp", file=sys.stderr)
        return 1

    archive = load_archive(Path(args.archive)) if Path(args.archive).is_dir() else []
    print(render(cycle, archive))
    if not archive:
        print("(no news archive yet; rendered titles come from the cycle journal)", file=sys.stderr)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
