

import json
import math
import sqlite3
import threading
from datetime import UTC, datetime, timedelta
from typing import Any


class PostMortemRepository:
    FTS_COLUMNS = ("llm_analysis", "lesson_learned", "verdict", "expected_vs_actual", "post_mortem_id")
    CONDITION_COLUMNS = (
        "trend_direction",
        "adx_at_entry",
        "rsi_at_entry",
        "atr_percentage_at_entry",
        "volatility_level",
        "choppiness_at_entry",
    )
    MIGRATION_COLUMNS = (*CONDITION_COLUMNS, "jev_classification")
    LESSON_MAX_AGE_DAYS = 90
    ADX_MATCH_TOLERANCE = 5.0
    RSI_MATCH_TOLERANCE = 7.0
    ATR_LOW_RATIO = 0.5
    ATR_HIGH_RATIO = 1.5
    CHOPPINESS_MATCH_TOLERANCE = 10.0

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
                        trend_direction    TEXT,
                        adx_at_entry       REAL,
                        rsi_at_entry       REAL,
                        atr_percentage_at_entry REAL,
                        volatility_level   TEXT,
                        choppiness_at_entry REAL,
                        jev_classification TEXT,
                        created_at         TEXT NOT NULL DEFAULT (datetime('now'))
                    );
                    CREATE INDEX IF NOT EXISTS idx_pm_created_at ON trade_post_mortem(created_at DESC);
                    CREATE INDEX IF NOT EXISTS idx_pm_symbol ON trade_post_mortem(symbol);
                """)
                columns = {row[1] for row in conn.execute("PRAGMA table_info(trade_post_mortem)")}
                missing = [column for column in self.MIGRATION_COLUMNS if column not in columns]
                if missing:
                    raise RuntimeError(
                        "trade_post_mortem is missing columns " + ", ".join(missing)
                        + "; run scripts/migrate_post_mortem_conditions.py --apply with the bot stopped"
                    )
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
        conditions: dict[str, Any] | None = None,
        jev_classification: dict[str, Any] | None = None,
    ) -> int:

        with self._lock:
            conn = self._get_conn()
            try:
                condition_values = [
                    (conditions or {}).get(column) for column in self.CONDITION_COLUMNS
                ]
                cursor = conn.execute(
                    """
                    INSERT INTO trade_post_mortem
                        (trade_id, symbol, direction, verdict, llm_analysis,
                         expected_vs_actual, lesson_learned, pnl_pct, close_reason,
                         trend_direction, adx_at_entry, rsi_at_entry,
                         atr_percentage_at_entry, volatility_level, choppiness_at_entry,
                         jev_classification)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (trade_id, symbol, direction, verdict, llm_analysis,
                     expected_vs_actual, lesson_learned, pnl_pct, close_reason,
                     *condition_values,
                     json.dumps(jev_classification) if jev_classification is not None else None),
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
                           llm_analysis, pnl_pct, close_reason, jev_classification, created_at
                    FROM trade_post_mortem
                    ORDER BY created_at DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
                return [dict(row) for row in rows]
            finally:
                conn.close()

    def get_post_mortem_for_trade(self, trade_id: int) -> dict[str, Any] | None:

        with self._lock:
            conn = self._get_conn()
            try:
                row = conn.execute(
                    """
                    SELECT * FROM trade_post_mortem
                    WHERE trade_id = ?
                    ORDER BY id DESC
                    LIMIT 1
                    """,
                    (trade_id,),
                ).fetchone()
                return dict(row) if row else None
            finally:
                conn.close()

    @staticmethod
    def _parse_created_at(value: Any) -> datetime | None:
        if not value:
            return None
        try:
            parsed = datetime.fromisoformat(str(value))
        except ValueError:
            return None
        if parsed.tzinfo is None:
            return parsed.replace(tzinfo=UTC)
        return parsed.astimezone(UTC)

    @staticmethod
    def _number(value: Any) -> float | None:
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            return None
        return parsed if math.isfinite(parsed) else None

    def _match_score(self, row: dict[str, Any], conditions: dict[str, Any]) -> float:
        score = 0.0
        trend = str(conditions.get("trend_direction") or "").upper()
        if trend and str(row.get("trend_direction") or "").upper() == trend:
            score += 3.0
        adx = self._number(conditions.get("adx"))
        row_adx = self._number(row.get("adx_at_entry"))
        if adx is not None and row_adx is not None and abs(adx - row_adx) <= self.ADX_MATCH_TOLERANCE:
            score += 2.0
        rsi = self._number(conditions.get("rsi"))
        row_rsi = self._number(row.get("rsi_at_entry"))
        if rsi is not None and row_rsi is not None and abs(rsi - row_rsi) <= self.RSI_MATCH_TOLERANCE:
            score += 2.0
        atr = self._number(conditions.get("atr_percentage"))
        row_atr = self._number(row.get("atr_percentage_at_entry"))
        if atr is not None and row_atr is not None and atr > 0 and row_atr > 0:
            ratio = row_atr / atr
            if self.ATR_LOW_RATIO <= ratio <= self.ATR_HIGH_RATIO:
                score += 2.0
        chop = self._number(conditions.get("choppiness"))
        row_chop = self._number(row.get("choppiness_at_entry"))
        if chop is not None and row_chop is not None and abs(chop - row_chop) <= self.CHOPPINESS_MATCH_TOLERANCE:
            score += 2.0
        volatility = str(conditions.get("volatility") or "").upper()
        if volatility and str(row.get("volatility_level") or "").upper() == volatility:
            score += 1.0
        return score

    def get_relevant_post_mortems(
        self,
        conditions: dict[str, Any] | None = None,
        limit: int = 5,
        max_age_days: int | None = None,
        now: datetime | None = None,
    ) -> list[dict[str, Any]]:
        if limit <= 0:
            return []
        current_time = (now or datetime.now(UTC)).astimezone(UTC)
        age_days = self.LESSON_MAX_AGE_DAYS if max_age_days is None else max_age_days
        cutoff = current_time - timedelta(days=age_days)
        selected_columns = [
            "id", "symbol", "direction", "verdict", "lesson_learned",
            "pnl_pct", "close_reason", "jev_classification", "created_at",
            *self.CONDITION_COLUMNS,
        ]
        cutoff_text = cutoff.strftime("%Y-%m-%d %H:%M:%S")
        with self._lock:
            conn = self._get_conn()
            try:
                rows = conn.execute(
                    f"SELECT {', '.join(selected_columns)} FROM trade_post_mortem "
                    "WHERE created_at >= ?",
                    (cutoff_text,),
                ).fetchall()
            finally:
                conn.close()
        ranked: list[tuple[datetime, dict[str, Any]]] = []
        for row in rows:
            record = dict(row)
            created_at = self._parse_created_at(record.get("created_at"))
            if created_at is None or created_at < cutoff:
                continue
            ranked.append((created_at, record))
        ranked.sort(key=lambda item: item[0], reverse=True)
        deduplicated: list[tuple[datetime, dict[str, Any]]] = []
        seen_verdicts: set[str] = set()
        for created_at, record in ranked:
            verdict = str(record.get("verdict") or "")
            if verdict in seen_verdicts:
                continue
            seen_verdicts.add(verdict)
            deduplicated.append((created_at, record))
        current = conditions or {}
        scored = [
            (self._match_score(record, current), created_at, record)
            for created_at, record in deduplicated
        ]
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [record for _, _, record in scored[:limit]]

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
