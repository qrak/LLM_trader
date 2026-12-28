

import math
import os
from datetime import UTC, datetime
from typing import Any

from src.logger.logger import Logger
from src.utils.data_utils import serialize_for_json
from src.utils.format_utils import FormatUtils
from src.utils.indicator_classifier import build_exit_execution_context

from .vector_memory_analytics import VectorMemoryAnalyticsMixin
from .vector_memory_context import VectorMemoryContextMixin
from .vector_memory_rules import VectorMemoryRulesMixin

MAX_BLOCKED_SNIPPET_CHARS = 200


def brain_store_path(data_dir: str | os.PathLike[str], symbol: str, timeframe: str) -> str:

    safe_symbol = str(symbol).replace("/", "_").replace("-", "_")
    return os.path.join(str(data_dir), "trading", f"brain_{safe_symbol}_{timeframe}")


class VectorMemoryService(
    VectorMemoryContextMixin,
    VectorMemoryRulesMixin,
    VectorMemoryAnalyticsMixin,
):
    COLLECTION_NAME = "trading_experiences"
    SEMANTIC_RULES_COLLECTION = "semantic_rules"
    BLOCKED_TRADES_COLLECTION = "system_constraints_rejections"
    RR_FLOOR_MIN_SAMPLE_SIZE = 10
    DECAY_HALF_LIFE_DIVISOR = 17
    MAX_DECAY_HALF_LIFE_DAYS = 30
    MAX_AGE_MULTIPLIER = 4
    RETRIEVAL_OVERFETCH_MULTIPLIER = 5
    MIN_EVIDENCE_TRADES = 3
    PRUNE_AGE_MULTIPLIER = 3
    STORAGE_VECTOR_DIMENSIONS = 768

    FACTOR_BUCKETS = ("LOW", "MEDIUM", "HIGH")
    FACTOR_NAMES = (
        "trend_alignment",
        "momentum_strength",
        "volume_support",
        "pattern_quality",
        "support_resistance",
    )
    POST_EXIT_AUDIT_KEYS = (
        "direction",
        "symbol",
        "exit_reason",
        "entry_price",
        "exit_epoch",
        "exit_timestamp",
        "hold_minutes",
        "original_sl",
        "original_tp",
        "atr_at_entry",
        "timeframe_minutes",
        "sl_atr_multiple",
        "tp_atr_multiple",
        "stop_modified_before_exit",
        "post_exit_audit_pending",
        "post_exit_audit_status",
        "post_exit_audited_at",
        "post_exit_horizon_candles",
        "post_exit_mfe_r",
        "post_exit_mae_r",
        "post_exit_tp_reached",
        "post_exit_wider_stop_tp",
        "post_exit_atr",
    )

    @classmethod
    def _derive_decay_window(cls, timeframe_minutes: int) -> tuple[int, int]:

        half_life_days = min(
            cls.MAX_DECAY_HALF_LIFE_DAYS,
            max(1, round(timeframe_minutes / cls.DECAY_HALF_LIFE_DIVISOR)),
        )
        return half_life_days, half_life_days * cls.MAX_AGE_MULTIPLIER

    def __init__(
        self,
        logger: Logger,
        chroma_client: Any,
        timeframe_minutes: int | None = None,
    ):

        if timeframe_minutes is None:
            raise ValueError("timeframe_minutes is required for VectorMemoryService")
        try:
            minutes = int(timeframe_minutes)
        except (TypeError, ValueError) as exc:
            raise ValueError("timeframe_minutes must be a positive integer") from exc
        if minutes <= 0:
            raise ValueError("timeframe_minutes must be a positive integer")
        self.logger = logger
        self._client = chroma_client
        self._collection: Any | None = None
        self._semantic_rules_collection: Any | None = None
        self._blocked_collection: Any | None = None
        self._initialized = False
        self._timeframe_minutes = minutes
        self._decay_half_life_days, self._max_age_days = self._derive_decay_window(
            minutes
        )
        self._placeholder_vectors: dict[int, list[float]] = {}

    @property
    def timeframe_minutes(self) -> int:

        return self._timeframe_minutes

    def _placeholder_embedding(self, collection: Any) -> list[float]:
        key = id(collection)
        if key not in self._placeholder_vectors:
            dimensions = self.STORAGE_VECTOR_DIMENSIONS
            try:
                sample = collection.get(limit=1, include=["embeddings"])
                embeddings = sample.get("embeddings") if isinstance(sample, dict) else None
                if embeddings is not None and len(embeddings):
                    dimensions = len(embeddings[0])
            except Exception as error:  # noqa: BLE001
                self.logger.debug("Could not inspect collection vector dimension: %s", error)
            self._placeholder_vectors[key] = [1.0] + [0.0] * (max(1, dimensions) - 1)
        return self._placeholder_vectors[key]

    def _get_or_create_clean_collection(self, name: str) -> Any:

        return self._client.get_or_create_collection(name=name, metadata={"hnsw:space": "cosine"})

    def _ensure_initialized(self) -> bool:

        if self._initialized:
            return True

        try:
            self.logger.info("Setting up VectorMemoryService collections...")

            self._collection = self._get_or_create_clean_collection(self.COLLECTION_NAME)
            self._semantic_rules_collection = self._get_or_create_clean_collection(self.SEMANTIC_RULES_COLLECTION)
            self._blocked_collection = self._get_or_create_clean_collection(self.BLOCKED_TRADES_COLLECTION)

            self._initialized = True
            collection = self._collection
            if collection is None:
                self.logger.error("VectorMemoryService collection setup returned None")
                self._initialized = False
                return False
            self.logger.info("VectorMemoryService collections ready: %s experiences stored", collection.count())
            return True

        except ImportError as e:
            self.logger.warning("VectorMemoryService unavailable (missing dependency): %s", e)
            return False
        except Exception as e:
            self.logger.error("Failed to initialize VectorMemoryService: %s", e, exc_info=True)# noqa: G201
            return False

    def _sanitize_metadata(self, metadata: dict[str, Any]) -> dict[str, Any]:

        sanitized: dict[str, Any] = {}
        serialized = serialize_for_json(metadata)

        for key, value in serialized.items():
            match value:
                case None:
                    continue
                case bool() | int() | str():
                    sanitized[key] = value
                case float():
                    if math.isfinite(value):
                        sanitized[key] = value
                    else:
                        self.logger.debug("Dropping non-finite metadata value: %s=%s", key, value)
                case _:
                    self.logger.debug("Dropping unsupported metadata value: %s=%r", key, value)
        return sanitized

    def store_experience(
        self,
        trade_id: str,
        market_context: str,
        outcome: str,
        pnl_pct: float,
        direction: str,
        confidence: str,
        reasoning: str,
        metadata: dict[str, Any] | None = None,
        symbol: str = "",
        close_reason: str = "",
    ) -> bool:

        if not self._ensure_initialized():
            self.logger.warning("VectorMemoryService not initialized, cannot store experience.")
            return False

        try:
            collection = self._collection
            if collection is None:
                self.logger.warning("VectorMemoryService collection missing after initialization.")
                return False

            meta = dict(metadata or {})
            document = self._build_experience_document(
                direction=direction,
                symbol=symbol,
                outcome=outcome,
                pnl_pct=pnl_pct,
                confidence=confidence,
                reasoning=reasoning,
                close_reason=close_reason,
                market_context=market_context,
                adx=meta.get("adx_at_entry"),
                rsi=meta.get("rsi_at_entry"),
                atr_pct=meta.get("atr_at_entry"),
                atr_percentage=meta.get("atr_percentage_at_entry"),
                volatility=meta.get("volatility_level", ""),
                macd_signal=meta.get("macd_signal", ""),
                bb_position=meta.get("bb_pos", ""),
                rr_ratio=meta.get("rr_ratio"),
                sl_pct=meta.get("sl_distance_pct"),
                tp_pct=meta.get("tp_distance_pct"),
                market_sentiment=meta.get("market_sentiment", ""),
                order_book_bias=meta.get("order_book_bias", ""),
                max_profit_pct=meta.get("max_profit_pct"),
                max_drawdown_pct=meta.get("max_drawdown_pct"),
                factor_scores={k: v for k, v in meta.items() if k.endswith("_score")},
                choppiness=meta.get("choppiness_at_entry"),
                volume_state=meta.get("volume_state", ""),
                trend_strength=meta.get("trend_strength"),
                rsi_level=meta.get("rsi_level", ""),
                bb_percent_b=meta.get("bb_percent_b"),
                pfe=meta.get("pfe_at_entry"),
                vwap_distance=meta.get("vwap_distance_pct"),
                chandelier_distance=meta.get("chandelier_distance_pct"),
                mfi=meta.get("mfi_at_entry"),
                cmf=meta.get("cmf_at_entry"),
                supertrend_signal=meta.get("supertrend_signal", ""),
                portfolio_pnl_pct=meta.get("portfolio_pnl_pct"),
                exit_execution_context=build_exit_execution_context(
                    stop_loss_type=meta.get("stop_loss_type"),
                    stop_loss_check_interval=meta.get("stop_loss_check_interval"),
                    take_profit_type=meta.get("take_profit_type"),
                    take_profit_check_interval=meta.get("take_profit_check_interval"),
                ),
            )

            embedding = self._placeholder_embedding(collection)

            trade_metadata: dict[str, Any] = {
                "outcome": outcome,
                "pnl_pct": pnl_pct,
                "direction": direction,
                "confidence": confidence,
                "market_context": market_context,
                "reasoning": reasoning,
                "timestamp": datetime.now(UTC).isoformat(),
            }
            if meta:
                market_regime = meta.pop("market_regime", "NEUTRAL")
                trade_metadata["market_regime"] = market_regime
                trade_metadata.update(meta)
            if close_reason:
                trade_metadata["close_reason"] = close_reason
            if symbol:
                trade_metadata["symbol"] = symbol

            trade_metadata = self._preserve_post_exit_audit_metadata(
                collection, trade_id, trade_metadata
            )
            trade_metadata = self._sanitize_metadata(trade_metadata)

            collection.upsert(
                ids=[trade_id],
                embeddings=[embedding],
                documents=[document],
                metadatas=[trade_metadata]
            )

            self.logger.info("Stored experience: %s %s", outcome, f"{pnl_pct:+.2f}%")
            self.logger.debug("Experience id %s", trade_id)
            return True

        except Exception as e:  # noqa: BLE001
            self.logger.error("Failed to store experience: %s", e)
            return False

    def _preserve_post_exit_audit_metadata(
        self,
        collection: Any,
        trade_id: str,
        metadata: dict[str, Any],
    ) -> dict[str, Any]:
        stored = collection.get(ids=[trade_id], include=["metadatas"])
        metadatas = stored.get("metadatas") if isinstance(stored, dict) else None
        if not metadatas or not isinstance(metadatas[0], dict):
            return metadata
        existing = metadatas[0]
        for key in self.POST_EXIT_AUDIT_KEYS:
            if key in existing:
                metadata[key] = existing[key]
        return metadata

    def experience_exists(self, trade_id: str) -> bool:

        if not self._ensure_initialized():
            return False
        collection = self._collection
        if collection is None:
            return False
        try:
            stored = collection.get(ids=[trade_id], include=["metadatas"])
        except Exception as e:  # noqa: BLE001
            self.logger.error("Failed to read experience %s: %s", trade_id, e)
            return False
        return bool(stored and stored.get("ids"))

    def get_pending_post_exit_audits(self) -> list[tuple[str, dict[str, Any]]]:

        if not self._ensure_initialized():
            return []
        collection = self._collection
        if collection is None:
            return []
        try:
            stored = collection.get(include=["metadatas"])
        except Exception as e:  # noqa: BLE001
            self.logger.error("Failed to read pending post-exit audits: %s", e)
            return []
        ids = stored.get("ids") if isinstance(stored, dict) else None
        metadatas = stored.get("metadatas") if isinstance(stored, dict) else None
        if not ids or not metadatas:
            return []
        return [
            (trade_id, dict(meta))
            for trade_id, meta in zip(ids, metadatas)
            if isinstance(meta, dict) and bool(meta.get("post_exit_audit_pending"))
        ]

    def update_experience_metadata(self, trade_id: str, updates: dict[str, Any]) -> bool:

        if not self._ensure_initialized():
            return False
        collection = self._collection
        if collection is None:
            return False
        try:
            stored = collection.get(ids=[trade_id], include=["metadatas"])
            if not stored or not stored.get("ids"):
                return False
            metadata = dict(stored["metadatas"][0] or {})
            metadata.update(updates)
            collection.update(
                ids=[trade_id],
                metadatas=[self._sanitize_metadata(metadata)],
            )
            return True
        except Exception as e:  # noqa: BLE001
            self.logger.error("Failed to update experience %s metadata: %s", trade_id, e)
            return False

    def store_blocked_trade(
        self,
        guard_type: str,
        direction: str,
        confidence: str,
        suggested_rr: float,
        required_rr: float,
        suggested_sl_pct: float,
        suggested_tp_pct: float,
        suggested_sl: float,
        suggested_tp: float,
        current_price: float,
        volatility_level: str,
        reasoning_snippet: str,
        metadata: dict[str, Any] | None = None,
    ) -> bool:

        reasoning_snippet = reasoning_snippet[:MAX_BLOCKED_SNIPPET_CHARS] if reasoning_snippet else ""
        if not self._ensure_initialized():
            self.logger.warning("VectorMemoryService not initialized, cannot store blocked trade.")
            return False

        try:
            collection = self._blocked_collection
            if collection is None:
                self.logger.warning("Blocked trades collection missing after initialization.")
                return False

            rr_delta = (
                suggested_rr - required_rr
                if (math.isfinite(suggested_rr) and math.isfinite(required_rr)) else 0.0
            )

            document_parts = [
                f"BLOCKED {direction} trade by {guard_type} guard.",
                f"Volatility: {volatility_level}.",
                f"LLM suggested R/R: {suggested_rr:.2f}, System requires: {required_rr:.2f} (delta: {rr_delta:+.2f}).",
                f"SL: {suggested_sl_pct*100:.2f}% from entry, TP: {suggested_tp_pct*100:.2f}% from entry.",
            ]
            if reasoning_snippet:
                document_parts.append(f"AI reasoning: {reasoning_snippet}")
            document = " ".join(document_parts)

            embedding = self._placeholder_embedding(collection)

            block_metadata: dict[str, Any] = {
                "guard_type": guard_type,
                "direction": direction,
                "confidence": confidence,
                "suggested_rr": suggested_rr,
                "required_rr": required_rr,
                "rr_delta": rr_delta,
                "suggested_sl_pct": suggested_sl_pct,
                "suggested_tp_pct": suggested_tp_pct,
                "suggested_sl": suggested_sl,
                "suggested_tp": suggested_tp,
                "current_price": current_price,
                "volatility_level": volatility_level,
                "reasoning_snippet": reasoning_snippet,
                "timestamp": datetime.now(UTC).isoformat(),
                "event_type": "system_rejection",
            }
            if metadata:
                block_metadata.update(metadata)

            block_metadata = self._sanitize_metadata(block_metadata)

            block_id = f"blocked_{datetime.now(UTC).strftime('%Y%m%d%H%M%S%f')}"
            collection.upsert(
                ids=[block_id],
                embeddings=[embedding],
                documents=[document],
                metadatas=[block_metadata],
            )

            self.logger.info(
                "Stored blocked trade: %s | guard=%s | LLM R/R=%.2f vs Required=%.2f",
                block_id, guard_type, suggested_rr, required_rr,
            )
            return True

        except Exception as e:  # noqa: BLE001
            self.logger.error("Failed to store blocked trade: %s", e)
            return False

    def store_guard_rejection(
        self,
        guard_type: str,
        direction: str,
        confidence: str,
        reason: str,
        metadata: dict[str, Any] | None = None,
    ) -> bool:
        snippet = reason[:MAX_BLOCKED_SNIPPET_CHARS] if reason else ""
        if not self._ensure_initialized():
            return False
        try:
            collection = self._blocked_collection
            if collection is None:
                return False
            document = f"BLOCKED {direction} trade by {guard_type}: {snippet}"
            block_metadata: dict[str, Any] = {
                "guard_type": guard_type,
                "direction": direction,
                "confidence": confidence,
                "reason": snippet,
                "reasoning_snippet": snippet,
                "timestamp": datetime.now(UTC).isoformat(),
                "event_type": "system_rejection",
                "feedback_kind": "guard_rejection",
            }
            if metadata:
                block_metadata.update(metadata)
            block_metadata = self._sanitize_metadata(block_metadata)
            collection.upsert(
                ids=[f"blocked_{datetime.now(UTC).strftime('%Y%m%d%H%M%S%f')}"],
                embeddings=[self._placeholder_embedding(collection)],
                documents=[document],
                metadatas=[block_metadata],
            )
            self.logger.info("Stored blocked guard event: %s | direction=%s", guard_type, direction)
            return True
        except Exception as e:  # noqa: BLE001
            self.logger.error("Failed to store blocked guard event: %s", e)
            return False

    def get_recent_blocked_trades(
        self,
        n: int = 10,
        guard_type: str | None = None,
        max_age_hours: int = 168,
    ) -> list[dict[str, Any]]:

        if not self._ensure_initialized():
            return []

        try:
            collection = self._blocked_collection
            if collection is None or collection.count() == 0:
                return []

            all_blocks = collection.get(include=["metadatas", "documents"])

            if not all_blocks or not all_blocks.get("ids"):
                return []

            blocked: list[dict[str, Any]] = []
            cutoff_dt = datetime.now(UTC)

            for i, block_id in enumerate(all_blocks["ids"]):
                meta = all_blocks["metadatas"][i] if all_blocks["metadatas"] else {}
                doc = all_blocks["documents"][i] if all_blocks["documents"] else ""

                if guard_type and meta.get("guard_type") != guard_type:
                    continue

                ts = meta.get("timestamp", "")
                try:
                    event_dt = datetime.fromisoformat(ts)
                    if event_dt.tzinfo is None:
                        event_dt = event_dt.replace(tzinfo=UTC)
                    age_hours = (cutoff_dt - event_dt).total_seconds() / 3600
                    if age_hours > max_age_hours:
                        continue
                except (TypeError, ValueError):
                    pass

                blocked.append({
                    "id": block_id,
                    "document": doc,
                    **meta,
                })

            blocked.sort(
                key=lambda b: b.get("timestamp", ""),
                reverse=True,
            )
            return blocked[:n]

        except Exception as e:  # noqa: BLE001
            self.logger.error("Failed to retrieve blocked trades: %s", e)
            return []

    def get_blocked_trade_count(self) -> int:

        if not self._ensure_initialized():
            return 0
        try:
            return self._blocked_collection.count()  # type: ignore
        except Exception:  # noqa: BLE001
            return 0

    def get_blocked_trade_feedback(
        self,
        n: int = 5,
        max_age_hours: int = 168,
    ) -> str:

        blocked = self.get_recent_blocked_trades(n=n, max_age_hours=max_age_hours)
        blocked = [
            b for b in blocked
            if b.get("guard_type") not in {"portfolio_loss_streak", "tp_regime_cap"}
        ]
        if not blocked:
            return ""

        lines = [
            "## CRITICAL FEEDBACK: System Rejections",
            "",
            ("The following trade suggestions were BLOCKED by risk guards. "
            "ADJUST your parameters before proposing the next trade."),
            "",
        ]

        by_guard: dict[str, list[dict[str, Any]]] = {}
        for b in blocked:
            gt = b.get("guard_type", "unknown")
            by_guard.setdefault(gt, []).append(b)

        for guard, events in sorted(by_guard.items()):
            guard_label = {
                "rr_minimum": "R/R Minimum Guard",
                "sl_clamp": "Stop-Loss Clamping",
                "tp_clamp": "Take-Profit Clamping",
                "sl_below_entry": "Invalid SL (wrong side of entry)",
                "tp_below_entry": "Invalid TP (wrong side of entry)",
                "sl_distance_max": "SL Too Far (max 10%)",
                "sl_distance_min": "SL Too Tight (min 1%)",
                "sl_initial_min": "Initial SL Too Tight (1 ATR / 1% / costs)",
                "sl_technical_min": "SL Too Tight (technical minimum)",
                "update_frequency": "Update Frequency Guard",
                "sl_tightening": "Premature SL Tightening Guard",
                "configured_symbol": "Configured Symbol Guard",
                "max_position_size": "Max Position Size Guard",
                "portfolio_daily_loss": "Portfolio Daily Loss Limit",
                "portfolio_loss_streak": "Portfolio Loss-Streak Cooldown",
                "portfolio_open_positions": "Portfolio Open-Position Limit",
                "portfolio_same_direction": "Portfolio Same-Direction Limit",
                "portfolio_exposure": "Portfolio Exposure Limit",
            }.get(guard, guard.replace("_", " ").title())

            lines.append(f"### {guard_label} ({len(events)} recent):")

            for i, ev in enumerate(events[:3]):
                direction = ev.get("direction", "N/A")
                confidence = ev.get("confidence", "?")
                vol = ev.get("volatility_level", "?")
                reasoning = ev.get("reasoning_snippet", "")

                lines.append(f"  {i+1}. {direction} ({confidence} confidence, {vol} volatility):")
                if guard == "sl_tightening":
                    price = ev.get("current_price")
                    progress = ev.get("price_progress")
                    minimum = ev.get("effective_min_progress")
                    if isinstance(price, (int, float)) and math.isfinite(price):
                        lines.append(f"     - Price at the check: {FormatUtils.fmt_price(price)}")
                    if isinstance(progress, (int, float)) and math.isfinite(progress):
                        lines.append(f"     - Progress toward TP: {progress:.2%}")
                    if isinstance(minimum, (int, float)) and math.isfinite(minimum):
                        lines.append(f"     - Minimum for a normal tightening: {minimum:.0%}")
                    if reasoning:
                        lines.append(f"     - Policy reason: {reasoning}")
                    continue
                if ev.get("feedback_kind") == "guard_rejection":
                    if reasoning:
                        lines.append(f"     - System block: {reasoning}")
                    continue
                suggested_rr = ev.get("suggested_rr", 0)
                required_rr = ev.get("required_rr", 0)
                rr_delta = ev.get("rr_delta", 0)
                sl_pct = ev.get("suggested_sl_pct", 0)
                tp_pct = ev.get("suggested_tp_pct", 0)
                if math.isfinite(suggested_rr) and math.isfinite(required_rr) and required_rr > 0:
                    lines.append(
                        f"     - Your R/R: {suggested_rr:.2f} | Required: {required_rr:.2f} "
                        f"(gap: {rr_delta:+.2f})"
                    )
                elif math.isfinite(suggested_rr):
                    lines.append(f"     - Your R/R: {suggested_rr:.2f}")
                if sl_pct > 0:
                    lines.append(f"     - Your SL: {sl_pct*100:.2f}% from entry")
                if tp_pct > 0:
                    lines.append(f"     - Your TP: {tp_pct*100:.2f}% from entry")
                if reasoning:
                    lines.append(f'     - Your thesis: "{reasoning}"')

        lines.extend([
            "",
            "### PRE-FLIGHT CHECKLIST (MANDATORY):",
                "- Before outputting BUY/SELL, verify the setup against the current Decision Rules (R/R floor only when one is active, SL beyond a supplied level and sized to ATR); historical values above are diagnostic only.",
            "- Compare your proposed SL/TP against the last rejection patterns above.",
            *(
                ["- If Decision Rules set a positive R/R floor and reasonable SL/TP cannot meet it, output HOLD."]
                if any(b.get("required_rr", 0) > 0 for b in blocked) else []
            ),
            "",
        ])

        return "\n".join(lines)

    def prune_aged_documents(self) -> dict[str, int]:

        if not self._ensure_initialized():
            return {}

        from datetime import timedelta

        prune_cutoff = datetime.now(UTC) - timedelta(
            days=self._max_age_days * self.PRUNE_AGE_MULTIPLIER
        )

        collections = [
            (self._collection, "trading_experiences"),
            (self._semantic_rules_collection, "semantic_rules"),
            (self._blocked_collection, "system_constraints_rejections"),
        ]

        removed: dict[str, int] = {}

        for coll, name in collections:
            if coll is None or coll.count() == 0:
                removed[name] = 0
                continue

            try:
                before = coll.count()
                all_data = coll.get(include=["metadatas"])
                if not all_data or not all_data.get("ids"):
                    removed[name] = 0
                    continue

                aged_ids: list[str] = []
                for i, doc_id in enumerate(all_data["ids"]):
                    meta = all_data["metadatas"][i] if all_data["metadatas"] else {}
                    if name == "semantic_rules" and meta.get("active", True):
                        continue

                    ts = meta.get("timestamp", "")
                    parsed_ts = self._parse_trade_timestamp(ts)
                    if parsed_ts == datetime.min.replace(tzinfo=UTC):
                        continue

                    if parsed_ts < prune_cutoff:
                        aged_ids.append(doc_id)

                if aged_ids:
                    coll.delete(ids=aged_ids)
                    after = coll.count()
                    removed[name] = before - after
                    self.logger.info(
                        "Pruned %d documents from %s (cutoff: %s, removed: %d → %d)",
                        len(aged_ids), name,
                        prune_cutoff.strftime("%Y-%m-%d"),
                        before, after,
                    )
                else:
                    removed[name] = 0
                    self.logger.debug(
                        "No prunable documents in %s (cutoff: %s, total: %d)",
                        name, prune_cutoff.strftime("%Y-%m-%d"), before,
                    )
            except Exception as e:  # noqa: BLE001
                self.logger.warning("Collection prune failed for %s: %s", name, e)
                removed[name] = 0

        return removed
