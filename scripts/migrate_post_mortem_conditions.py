from __future__ import annotations

import argparse
import hashlib
import sqlite3
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.managers.post_mortem_repository import PostMortemRepository


class PostMortemConditionMigrator:
    TABLE = "trade_post_mortem"

    def __init__(self, database: Path) -> None:
        self.database = Path(database)

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.database), timeout=5.0)

    def inspect(self) -> dict[str, object]:
        with self._connect() as conn:
            table = conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name = ?",
                (self.TABLE,),
            ).fetchone()
            if table is None:
                return {"database": str(self.database), "table": False, "missing": [], "rows": 0}
            columns = {row[1] for row in conn.execute(f"PRAGMA table_info({self.TABLE})")}
            missing = [column for column in PostMortemRepository.MIGRATION_COLUMNS if column not in columns]
            rows = int(conn.execute(f"SELECT COUNT(*) FROM {self.TABLE}").fetchone()[0])
            fingerprint = hashlib.sha256(
                f"{self.database}|{sorted(columns)}|{missing}|{rows}".encode()
            ).hexdigest()[:16]
            return {
                "database": str(self.database),
                "table": True,
                "missing": missing,
                "rows": rows,
                "fingerprint": fingerprint,
            }

    def apply(self) -> dict[str, object]:
        report = self.inspect()
        missing = cast(list[str], report["missing"])
        if not report["table"] or not missing:
            report["changed"] = False
            return report
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        backup = self.database.with_name(f"{self.database.name}.bak-{stamp}")
        with self._connect() as source, sqlite3.connect(str(backup)) as target:
            source.backup(target)
        with self._connect() as conn:
            for column in missing:
                column_type = "REAL" if column in (
                    "adx_at_entry", "rsi_at_entry", "atr_percentage_at_entry", "choppiness_at_entry",
                ) else "TEXT"
                conn.execute(f"ALTER TABLE {self.TABLE} ADD COLUMN {column} {column_type}")
            conn.commit()
        report["changed"] = True
        report["backup"] = str(backup)
        return report


class PostMortemConditionMigrationCli:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args

    def databases(self) -> list[Path]:
        if self.args.db:
            return [Path(item) for item in self.args.db]
        root = Path(self.args.data_dir)
        candidates = [root / "trading" / "trade_history.db"]
        candidates.extend(sorted(root.glob("markets/*/trading/trade_history.db")))
        return [path for path in candidates if path.is_file()]

    def run(self) -> int:
        databases = self.databases()
        if not databases:
            print("No trade_history.db files found")
            return 1
        for database in databases:
            migrator = PostMortemConditionMigrator(database)
            report = migrator.apply() if self.args.apply else migrator.inspect()
            print(report)
        return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Add missing trade_post_mortem columns (entry conditions and Jev classification).",
        epilog="Stop the bot before --apply; run without --apply first to review the dry-run report.",
    )
    parser.add_argument("--db", action="append", default=[], help="Explicit trade_history.db path")
    parser.add_argument("--data-dir", default="data", help="Data directory used for discovery")
    parser.add_argument("--apply", action="store_true", help="Back up each database and add missing columns")
    return parser


def main() -> int:
    return PostMortemConditionMigrationCli(build_parser().parse_args()).run()


if __name__ == "__main__":
    raise SystemExit(main())
