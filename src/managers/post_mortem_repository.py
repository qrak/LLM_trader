

import sqlite3
import threading
from typing import Any


class PostMortemRepository:
    FTS_COLUMNS = ("llm_analysis", "lesson_learned", "verdict", "expected_vs_actual", "post_mortem_id")

    def __init__(self, logger: Any, db_path: str) -> None:

        self.logger = logger
        self._db_path = db_path
        self._lock = threading.Lock()
        self._init_schema()

    def _get_conn(self) -> sqlite3.Connection:

        conn = sqlite3.connect(self._db_path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:

        with self._lock:
            conn = self._get_conn()
            try:
                conn.executescript("""
                    CREATE TABLE IF NOT EXISTS trade_post_mortem (
                        id                 INTEGER PRIMARY KEY AUTOINCREMENT,
                        trade_id           INTEGER,
                        symbol             TEXT NOT NULL,
                        direction          TEXT,
                        verdict            TEXT NOT NULL,
                        llm_analysis       TEXT NOT NULL,
                        expected_vs_actual TEXT,
                        lesson_learned     TEXT NOT NULL,
                        pnl_pct            REAL,
                        close_reason       TEXT,
                        created_at         TEXT NOT NULL DEFAULT (datetime('now'))
                    );
                    CREATE INDEX IF NOT EXISTS idx_pm_created_at ON trade_post_mortem(created_at DESC);
                    CREATE INDEX IF NOT EXISTS idx_pm_symbol ON trade_post_mortem(symbol);
                """)
                self._ensure_fts_index(conn)
                conn.commit()
            finally:
                conn.close()

    def _ensure_fts_index(self, conn: sqlite3.Connection) -> None:

        columns = tuple(row[1] for row in conn.execute("PRAGMA table_info(trade_post_mortem_fts)"))
        stale = columns != self.FTS_COLUMNS or conn.execute(
            "SELECT 1 FROM trade_post_mortem_fts WHERE verdict IS NULL LIMIT 1"
        ).fetchone() is not None
        if not stale:
            return
        conn.executescript("""
            DROP TABLE IF EXISTS trade_post_mortem_fts;
            CREATE VIRTUAL TABLE trade_post_mortem_fts USING fts5(
                llm_analysis, lesson_learned, verdict, expected_vs_actual, post_mortem_id UNINDEXED
            );
            INSERT INTO trade_post_mortem_fts
                (llm_analysis, lesson_learned, verdict, expected_vs_actual, post_mortem_id)
            SELECT llm_analysis, lesson_learned, verdict, expected_vs_actual, id FROM trade_post_mortem;
        """)

    def insert_post_mortem(
        self,
        trade_id: int | None,
        symbol: str,
        direction: str | None,
        verdict: str,
        llm_analysis: str,
        expected_vs_actual: str | None,
        lesson_learned: str,
        pnl_pct: float | None,
        close_reason: str | None,
    ) -> int:

        with self._lock:
            conn = self._get_conn()
            try:
                cursor = conn.execute(
                    """
                    INSERT INTO trade_post_mortem
                        (trade_id, symbol, direction, verdict, llm_analysis,
                         expected_vs_actual, lesson_learned, pnl_pct, close_reason)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (trade_id, symbol, direction, verdict, llm_analysis,
                     expected_vs_actual, lesson_learned, pnl_pct, close_reason),
                )
                post_mortem_id = cursor.lastrowid
                conn.execute(
                    """
                    INSERT INTO trade_post_mortem_fts
                        (llm_analysis, lesson_learned, verdict, expected_vs_actual, post_mortem_id)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (llm_analysis, lesson_learned, verdict, expected_vs_actual, post_mortem_id),
                )
                conn.commit()
                return int(post_mortem_id or 0)
            finally:
                conn.close()

    def get_recent_post_mortems(self, limit: int = 5) -> list[dict[str, Any]]:

        with self._lock:
            conn = self._get_conn()
            try:
                rows = conn.execute(
                    """
                    SELECT id, symbol, direction, verdict, lesson_learned,
                           llm_analysis, pnl_pct, close_reason, created_at
                    FROM trade_post_mortem
                    ORDER BY created_at DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
                return [dict(row) for row in rows]
            finally:
                conn.close()

    def search_post_mortems(self, query: str, limit: int = 20) -> list[dict[str, Any]]:

        with self._lock:
            conn = self._get_conn()
            try:
                rows = conn.execute(
                    """
                    SELECT pm.*, rank
                    FROM trade_post_mortem_fts fts
                    JOIN trade_post_mortem pm ON pm.id = fts.post_mortem_id
                    WHERE trade_post_mortem_fts MATCH ?
                    ORDER BY rank
                    LIMIT ?
                    """,
                    (query, limit),
                ).fetchall()
                return [dict(row) for row in rows]
            except sqlite3.OperationalError as e:
                self.logger.warning("FTS5 search failed for query '%s': %s", query, e)
                raise ValueError(f"Invalid search query: {e}") from e
            finally:
                conn.close()
