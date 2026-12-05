

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

from .vector_memory_context import VectorMemoryContextMixin

EXPERIENCES_COLLECTION = "trading_experiences"


class BrainStoreReader:
    def __init__(self, brain_dir: str | Path) -> None:
        self.brain_dir = Path(brain_dir)

    @classmethod
    def latest(cls, root: str | Path) -> BrainStoreReader | None:

        candidates = sorted(
            Path(root).glob("brain_*/chroma.sqlite3"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        return cls(candidates[0].parent) if candidates else None

    @property
    def database(self) -> Path:
        return self.brain_dir / "chroma.sqlite3"

    def experiences(self, *, include_updates: bool = False) -> list[dict[str, Any]]:

        if not self.database.is_file():
            return []
        with closing(self._connect_ro()) as connection:
            rows = connection.execute(
                "SELECT em.id, em.key, em.string_value, em.int_value, em.float_value, em.bool_value "
                "FROM embedding_metadata em "
                "JOIN embeddings e ON e.id = em.id "
                "JOIN segments s ON s.id = e.segment_id "
                "JOIN collections c ON c.id = s.collection "
                "WHERE c.name = ? ORDER BY em.id",
                (EXPERIENCES_COLLECTION,),
            ).fetchall()
        trades: dict[int, dict[str, Any]] = {}
        for row_id, key, string_value, int_value, float_value, bool_value in rows:
            value = next(
                (candidate for candidate in
                 (string_value, float_value, int_value, bool_value)
                 if candidate is not None),
                None,
            )
            trades.setdefault(row_id, {})[key] = value
        experiences = list(trades.values())
        if include_updates:
            return experiences
        return [experience for experience in experiences if experience.get("outcome") != "UPDATE"]

    def similar_context(
        self,
        context: str,
        limit: int = 5,
        current_atr_percentage: float | None = None,
    ) -> list[dict[str, Any]]:

        scored = [
            (VectorMemoryContextMixin.condition_match_score(experience, context, current_atr_percentage), experience)
            for experience in self.experiences()
        ]
        scored.sort(
            key=lambda pair: (pair[0] is not None, pair[0] if pair[0] is not None else 0.0),
            reverse=True,
        )
        capped = max(1, min(int(limit), 50))
        return [
            {
                "condition_match": score,
                "direction": experience.get("direction"),
                "outcome": experience.get("outcome"),
                "pnl_pct": experience.get("pnl_pct"),
                "timestamp": experience.get("timestamp"),
                "market_context": experience.get("market_context"),
                "reasoning": (experience.get("reasoning") or "")[:400],
            }
            for score, experience in scored[:capped]
        ]

    def _connect_ro(self) -> sqlite3.Connection:
        connection = sqlite3.connect(f"{self.database.resolve().as_uri()}?mode=ro", uri=True, timeout=5)
        connection.execute("PRAGMA query_only = ON")
        return connection
