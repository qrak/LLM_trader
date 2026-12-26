

import math
from datetime import UTC, datetime
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.logger.logger import Logger

from .vector_memory import VectorMemoryService


class PostExitAuditService:
    HORIZON_CANDLES = 4
    WIDER_STOP_MULTIPLE = 1.5

    def __init__(self, logger: Logger, vector_memory: VectorMemoryService):
        self.logger = logger
        self.vector_memory = vector_memory

    def resolve_pending(self, symbol: str, candles: NDArray[np.float64] | None) -> int:
        if candles is None or len(candles) == 0:
            return 0
        resolved = 0
        for trade_id, meta in self.vector_memory.get_pending_post_exit_audits():
            if str(meta.get("symbol") or "") != str(symbol):
                continue
            updates = self._audit(meta, candles)
            if updates is None:
                continue
            if self.vector_memory.update_experience_metadata(trade_id, updates):
                resolved += 1
        return resolved

    @classmethod
    def _audit(cls, meta: dict[str, Any], candles: NDArray[np.float64]) -> dict[str, Any] | None:
        parsed = cls._parse_trade(meta)
        if parsed is None:
            return {
                "post_exit_audit_pending": False,
                "post_exit_audit_status": "insufficient_metadata",
            }
        exit_epoch, timeframe_minutes, entry, stop, target, atr = parsed
        direction = str(meta.get("direction") or "").upper()
        if direction not in ("LONG", "SHORT"):
            return {
                "post_exit_audit_pending": False,
                "post_exit_audit_status": "insufficient_metadata",
            }
        window, failure = cls._four_candle_window(candles, exit_epoch, timeframe_minutes)
        if window is None:
            if failure is None:
                return None
            return {
                "post_exit_audit_pending": False,
                "post_exit_audit_status": failure,
            }
        sign = 1.0 if direction == "LONG" else -1.0
        highs = window[:, 2].astype(float)
        lows = window[:, 3].astype(float)
        if sign > 0:
            max_favorable_pct = max(0.0, float(np.max(highs - entry) / entry * 100.0))
            max_adverse_pct = max(0.0, float(np.max(entry - lows) / entry * 100.0))
            tp_reached = bool(np.any(highs >= target))
        else:
            max_favorable_pct = max(0.0, float(np.max(entry - lows) / entry * 100.0))
            max_adverse_pct = max(0.0, float(np.max(highs - entry) / entry * 100.0))
            tp_reached = bool(np.any(lows <= target))
        risk_distance = abs(entry - stop)
        if risk_distance <= 0:
            return {
                "post_exit_audit_pending": False,
                "post_exit_audit_status": "insufficient_metadata",
            }
        risk_pct = risk_distance / entry * 100.0
        wider_stop = entry - sign * risk_distance * cls.WIDER_STOP_MULTIPLE
        wider_stop_tp = cls._reaches_target_before_stop(window, sign, wider_stop, target)
        return {
            "post_exit_audit_pending": False,
            "post_exit_audit_status": "complete",
            "post_exit_audited_at": datetime.now(UTC).isoformat(),
            "post_exit_horizon_candles": cls.HORIZON_CANDLES,
            "post_exit_mfe_r": round(max_favorable_pct / risk_pct, 4),
            "post_exit_mae_r": round(-max_adverse_pct / risk_pct, 4),
            "post_exit_tp_reached": tp_reached,
            "post_exit_wider_stop_tp": bool(wider_stop_tp),
            "post_exit_atr": atr,
        }

    @staticmethod
    def _reaches_target_before_stop(
        window: NDArray[np.float64], sign: float, stop: float, target: float
    ) -> bool:
        for candle in window:
            high = float(candle[2])
            low = float(candle[3])
            if sign > 0:
                if low <= stop:
                    return False
                if high >= target:
                    return True
            else:
                if high >= stop:
                    return False
                if low <= target:
                    return True
        return False

    @classmethod
    def _four_candle_window(
        cls,
        candles: NDArray[np.float64],
        exit_epoch: float,
        timeframe_minutes: int,
    ) -> tuple[NDArray[np.float64] | None, str | None]:
        timeframe_ms = max(1, timeframe_minutes) * 60_000
        start_ms = math.ceil(exit_epoch * 1000.0 / timeframe_ms) * timeframe_ms
        timestamps = candles[:, 0].astype(float)
        if timestamps.size == 0:
            return None, None
        expected = np.array(
            [start_ms + index * timeframe_ms for index in range(cls.HORIZON_CANDLES)],
            dtype=float,
        )
        if float(np.max(timestamps)) < float(expected[-1]):
            return None, None
        by_timestamp = {float(timestamp): index for index, timestamp in enumerate(timestamps)}
        rows = []
        for timestamp in expected:
            index = by_timestamp.get(float(timestamp))
            if index is None:
                return None, "insufficient_data"
            rows.append(candles[index])
        return np.asarray(rows, dtype=np.float64), None

    @staticmethod
    def _parse_trade(meta: dict[str, Any]) -> tuple[float, int, float, float, float, float] | None:
        exit_epoch = PostExitAuditService._optional_float(meta.get("exit_epoch"))
        timeframe_minutes = PostExitAuditService._optional_int(meta.get("timeframe_minutes"))
        entry = PostExitAuditService._optional_float(meta.get("entry_price"))
        stop = PostExitAuditService._optional_float(meta.get("original_sl"))
        target = PostExitAuditService._optional_float(meta.get("original_tp"))
        atr = PostExitAuditService._optional_float(meta.get("atr_at_entry"))
        if (
            exit_epoch is None
            or timeframe_minutes is None
            or entry is None
            or stop is None
            or target is None
            or atr is None
        ):
            return None
        values = (exit_epoch, entry, stop, target, atr)
        if timeframe_minutes <= 0 or not all(math.isfinite(value) and value > 0 for value in values):
            return None
        return exit_epoch, timeframe_minutes, entry, stop, target, atr

    @staticmethod
    def _optional_float(value: Any) -> float | None:
        if value is None:
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _optional_int(value: Any) -> int | None:
        if value is None:
            return None
        try:
            return int(value)
        except (TypeError, ValueError):
            return None
