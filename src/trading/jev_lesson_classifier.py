from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.utils.jev_client import JevClient

MISTAKE_TYPES: dict[str, str] = {
    "none": "no mistake; process followed",
    "unconfirmed": "cause cannot be attributed from the available evidence",
    "premature_entry": "entered before confirmation",
    "chased_entry": "entered late, after the move",
    "ignored_regime": "entered against the market regime",
    "stop_too_tight": "stopped out by noise within a valid setup",
    "premature_exit": "exited before the thesis played out",
    "held_loser": "held a losing trade past invalidation",
    "news_shock": "adverse news move drove the outcome",
    "execution": "fill, sizing or order problem",
    "other": "another mistake",
}


class JevLessonClassifier:
    def __init__(self, logger: Any, client: JevClient | None, journal_path: Path, model: str) -> None:

        self.logger = logger
        self.client = client
        self.journal_path = journal_path
        self.model = model

    async def classify(self, *, trade: dict[str, Any], post_mortem: Any) -> dict[str, Any] | None:

        if self.client is None:
            return None
        state = self._build_state(trade, post_mortem)
        started = time.perf_counter()
        journal_entry: dict[str, Any] = {
            "ts": datetime.now(UTC).isoformat(),
            "symbol": state.get("symbol"),
            "close_reason": state.get("close_reason"),
            "model": self.model,
            "stop_origin": state.get("stop_origin"),
        }
        try:
            response = await self.client.ask(state, self._questions())
            mistake_type = response.choice("mistake_type")
            if mistake_type not in MISTAKE_TYPES:
                mistake_type = "other"
            mistake_confidence = response.choice_confidence("mistake_type")
            if mistake_type == "stop_too_tight" and state.get("stop_origin") != "model":
                mistake_type = "unconfirmed"
                mistake_confidence = None
            classification = {
                "model": response.model,
                "mistake_type": mistake_type,
                "mistake_confidence": mistake_confidence,
                "stop_origin": state.get("stop_origin"),
                "process_valid": response.noul("process_valid"),
                "lesson_actionable": response.noul("lesson_actionable"),
                "lesson_consistent": response.noul("lesson_consistent"),
                "input_tokens": response.input_tokens,
                "cost_usd": response.cost_usd,
                "latency_ms": response.latency_ms,
                "error": None,
            }
        except Exception as exc:  # noqa: BLE001
            error = str(exc)[:200] or exc.__class__.__name__
            self.logger.warning("Jev lesson classification failed open: %s", error)
            journal_entry.update({
                "latency_ms": int((time.perf_counter() - started) * 1000),
                "error": error,
            })
            self._append_journal(journal_entry)
            return None
        journal_entry.update({
            "model": classification["model"],
            "mistake_type": classification["mistake_type"],
            "mistake_confidence": classification["mistake_confidence"],
            "stop_origin": classification["stop_origin"],
            "process_valid": classification["process_valid"],
            "lesson_actionable": classification["lesson_actionable"],
            "lesson_consistent": classification["lesson_consistent"],
            "input_tokens": classification["input_tokens"],
            "cost_usd": classification["cost_usd"],
            "latency_ms": classification["latency_ms"],
            "error": None,
        })
        self._append_journal(journal_entry)
        return classification

    @staticmethod
    def _build_state(trade: dict[str, Any], post_mortem: Any) -> dict[str, Any]:

        if isinstance(post_mortem, dict):
            post_mortem_fields = {
                "verdict": post_mortem.get("verdict"),
                "lesson": post_mortem.get("lesson_learned") or post_mortem.get("lesson"),
                "expected_vs_actual": post_mortem.get("expected_vs_actual"),
            }
        else:
            post_mortem_fields = {
                "verdict": getattr(post_mortem, "verdict", None),
                "lesson": getattr(post_mortem, "lesson_learned", None),
                "expected_vs_actual": getattr(post_mortem, "expected_vs_actual", None),
            }
        stop_origin = trade.get("stop_origin")
        if stop_origin not in ("bot", "model", "unknown"):
            stop_origin = "unknown"
        return {
            "symbol": trade.get("symbol"),
            "direction": trade.get("direction"),
            "pnl_pct": trade.get("pnl_pct"),
            "close_reason": trade.get("close_reason"),
            "entry_price": trade.get("entry_price"),
            "exit_price": trade.get("exit_price"),
            "initial_stop": trade.get("initial_stop"),
            "final_stop": trade.get("final_stop"),
            "stop_updates": trade.get("stop_updates") or [],
            "stop_origin": stop_origin,
            "indicators": trade.get("indicators") or {},
            "conditions": trade.get("conditions") or {},
            "entry_reasoning": trade.get("entry_reasoning"),
            "post_mortem": post_mortem_fields,
        }

    @staticmethod
    def _questions() -> dict[str, Any]:

        return {
            "mistake_type": {
                "type": "choice",
                "instructions": (
                    "Which model process mistake best describes this closed trade? Classify fault, not outcome: "
                    "a losing trade can have no process mistake. Use initial_stop, final_stop, stop_updates and "
                    "stop_origin; a stop moved by the bot is not a model mistake. Choose stop_too_tight only when "
                    "stop_origin is model. Use unconfirmed for insufficient evidence, not for unrelated mistakes."
                ),
                "criteria": MISTAKE_TYPES,
            },
            "process_valid": {
                "type": "noul",
                "instructions": "Was the entry and exit process valid according to the plan, regardless of outcome?",
                "criteria": {
                    "true": "plan followed and protection respected",
                    "false": "process violated",
                },
            },
            "lesson_actionable": {
                "type": "noul",
                "instructions": "Does the lesson state a concrete action for future trades?",
                "criteria": {"true": "concrete and actionable", "false": "vague or not actionable"},
            },
            "lesson_consistent": {
                "type": "noul",
                "instructions": "Is the lesson consistent with the recorded facts and verdict?",
                "criteria": {"true": "consistent with the facts", "false": "contradicts the facts"},
            },
        }

    def _append_journal(self, entry: dict[str, Any]) -> None:

        try:
            self.journal_path.parent.mkdir(parents=True, exist_ok=True)
            with self.journal_path.open("a", encoding="utf-8") as journal:
                journal.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except OSError as exc:
            self.logger.warning("Jev lesson journal write failed: %s", exc)
