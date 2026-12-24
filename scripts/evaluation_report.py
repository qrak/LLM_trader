from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import sqlite3
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.trading.brain_store_reader import BrainStoreReader

RULES_COLLECTION = "semantic_rules"
BOOTSTRAP_SAMPLES = 1000
MIN_SHADOW_SAMPLE = 5
MIN_BUCKET_SAMPLE = 3
MIN_MISSED_PCT = 0.5
TP_OVERSHOOT_RATIO = 1.25
CATEGORY_ORDER = ("take_profit", "stop_loss", "voluntary", "other")


def _finite(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _optional_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    return None


class ReportMath:
    @staticmethod
    def mean(values: list[float]) -> float | None:
        return sum(values) / len(values) if values else None

    @staticmethod
    def median(values: list[float]) -> float | None:
        if not values:
            return None
        ordered = sorted(values)
        middle = len(ordered) // 2
        if len(ordered) % 2:
            return ordered[middle]
        return (ordered[middle - 1] + ordered[middle]) / 2

    @staticmethod
    def wilson(wins: int, total: int) -> list[float] | None:
        if total <= 0:
            return None
        z = 1.96
        p = wins / total
        denominator = 1 + z * z / total
        centre = (p + z * z / (2 * total)) / denominator
        margin = z * math.sqrt((p * (1 - p) + z * z / (4 * total)) / total) / denominator
        return [max(0.0, centre - margin), min(1.0, centre + margin)]

    @staticmethod
    def bootstrap_ci(values: list[float], total: bool = False, seed: int = 0) -> list[float] | None:
        if len(values) < 2:
            return None
        rng = random.Random(seed)
        samples = []
        for _ in range(BOOTSTRAP_SAMPLES):
            draw = [rng.choice(values) for _ in values]
            samples.append(sum(draw) if total else sum(draw) / len(draw))
        samples.sort()
        low = samples[int(0.025 * (len(samples) - 1))]
        high = samples[int(0.975 * (len(samples) - 1))]
        return [low, high]

    @staticmethod
    def fmt(value: float | None, digits: int = 2, sign: bool = False) -> str:
        if value is None:
            return "-"
        return f"{value:+.{digits}f}" if sign else f"{value:.{digits}f}"

    @staticmethod
    def fmt_ci(ci: list[float] | None, digits: int = 2, percent: bool = False) -> str:
        if ci is None:
            return "-"
        if percent:
            return f"[{ci[0] * 100:.1f}%, {ci[1] * 100:.1f}%]"
        return f"[{ci[0]:+.{digits}f}, {ci[1]:+.{digits}f}]"


class RuleMetadataReader:
    @classmethod
    def load(cls, database: Path) -> dict[str, dict[str, Any]]:
        if not database.is_file():
            return {}
        connection = sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro", uri=True, timeout=5)
        try:
            connection.execute("PRAGMA query_only = ON")
            rows = connection.execute(
                "SELECT e.embedding_id, em.key, em.string_value, em.int_value, em.float_value, em.bool_value "
                "FROM embedding_metadata em "
                "JOIN embeddings e ON e.id = em.id "
                "JOIN segments s ON s.id = e.segment_id "
                "JOIN collections c ON c.id = s.collection "
                "WHERE c.name = ?",
                (RULES_COLLECTION,),
            ).fetchall()
        except sqlite3.Error:
            return {}
        finally:
            connection.close()
        rules: dict[str, dict[str, Any]] = {}
        for rule_id, key, string_value, int_value, float_value, bool_value in rows:
            value = next(
                (item for item in (string_value, float_value, int_value, bool_value) if item is not None), None
            )
            rules.setdefault(str(rule_id), {})[str(key)] = value
        return rules


@dataclass(frozen=True, slots=True)
class MarketInfo:
    market_id: str
    pair: str
    timeframe: str
    exchange: str
    provider: str
    database: Path
    rules: dict[str, dict[str, Any]] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class MarketStore:
    info: MarketInfo
    experiences: tuple[dict[str, Any], ...]


class BrainMarketLoader:
    @classmethod
    def load(cls, root: Path, selector: str | None = None) -> list[MarketStore]:
        markets_dir = root / "markets"
        if not markets_dir.is_dir():
            return []
        index = cls._index(markets_dir)
        stores = []
        for market_dir in sorted(path for path in markets_dir.iterdir() if path.is_dir()):
            reader = BrainStoreReader.latest(market_dir / "trading")
            if reader is None:
                continue
            info = cls._info(market_dir, index, reader.brain_dir)
            if selector and not (
                info.market_id.startswith(selector) or info.pair == selector
                or f"{info.pair}:{info.timeframe}" == selector
            ):
                continue
            experiences = tuple(reader.experiences(include_updates=True))
            stores.append(MarketStore(info, experiences))
        return stores

    @staticmethod
    def _index(markets_dir: Path) -> dict[str, Any]:
        path = markets_dir / "index.json"
        if not path.is_file():
            return {}
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return payload if isinstance(payload, dict) else {}

    @classmethod
    def _info(cls, market_dir: Path, index: dict[str, Any], brain_dir: Path) -> MarketInfo:
        market_id = market_dir.name
        known = (index.get("markets") or {}).get(market_id) if isinstance(index.get("markets"), dict) else None
        info = dict(known) if isinstance(known, dict) else {}
        manifest_path = market_dir / "manifest.json"
        if manifest_path.is_file():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                market = manifest.get("market") if isinstance(manifest, dict) else None
                if isinstance(market, dict):
                    for key in ("pair", "timeframe", "exchange", "provider", "resolved_provider"):
                        if market.get(key) is not None and info.get(key) is None:
                            info[key] = market[key]
            except (OSError, ValueError):
                pass
        pair = str(info.get("pair") or "")
        timeframe = str(info.get("timeframe") or "")
        if not pair or not timeframe:
            stem = brain_dir.name.removeprefix("brain_")
            inferred_pair, _, inferred_tf = stem.rpartition("_")
            pair = pair or inferred_pair.replace("_", "/")
            timeframe = timeframe or inferred_tf
        provider = str(info.get("resolved_provider") or info.get("provider") or "")
        database = brain_dir / "chroma.sqlite3"
        return MarketInfo(
            market_id=market_id, pair=pair, timeframe=timeframe,
            exchange=str(info.get("exchange") or ""), provider=provider,
            database=database, rules=RuleMetadataReader.load(database),
        )


@dataclass(slots=True)
class TradeRecord:
    market: MarketInfo
    meta: dict[str, Any]
    entry_time: datetime | None
    outcome: str
    is_win: bool
    pnl_booked: float | None
    pnl_net: float | None
    pnl_source: str
    costs_complete: bool | None
    confidence: str
    direction: str
    entry_action: str
    exit_reason: str
    exit_category: str
    mfe_pct: float | None
    mae_pct: float | None
    tp_pct: float | None
    sl_pct: float | None
    rr_ratio: float | None
    mfe_r: float | None
    mae_r: float | None
    realized_r: float | None
    tp_progress_at_peak: float | None
    tp_reached_at_peak: bool | None
    shadow_rule_id: str | None
    updates: tuple[dict[str, Any], ...] = ()

    @classmethod
    def from_metadata(
        cls, market: MarketInfo, meta: dict[str, Any], updates: tuple[dict[str, Any], ...]
    ) -> TradeRecord:
        pnl_booked = _finite(meta.get("pnl_pct"))
        pnl_net_pct = _finite(meta.get("pnl_net_pct"))
        pnl_net = pnl_net_pct if pnl_net_pct is not None else pnl_booked
        pnl_source = "pnl_net_pct" if pnl_net_pct is not None else ("pnl_pct" if pnl_booked is not None else "missing")
        costs_complete = _optional_bool(meta.get("pnl_costs_complete"))
        mfe_raw = _finite(meta.get("max_profit_pct"))
        mae_raw = _finite(meta.get("max_drawdown_pct"))
        mfe_pct = mfe_raw if mfe_raw is not None and mfe_raw > 0 else None
        mae_pct = mae_raw if mae_raw is not None and mae_raw < 0 else None
        sl_fraction = _finite(meta.get("sl_distance_pct"))
        tp_fraction = _finite(meta.get("tp_distance_pct"))
        sl_pct = sl_fraction * 100 if sl_fraction is not None and sl_fraction > 0 else None
        tp_pct = tp_fraction * 100 if tp_fraction is not None and tp_fraction > 0 else None
        explicit_mfe_r = _finite(meta.get("mfe_r"))
        explicit_mae_r = _finite(meta.get("mae_r"))
        explicit_realized_r = _finite(meta.get("realized_r"))
        mfe_r = explicit_mfe_r if explicit_mfe_r is not None and explicit_mfe_r > 0 else (
            mfe_pct / sl_pct if mfe_pct is not None and sl_pct else None)
        mae_r = explicit_mae_r if explicit_mae_r is not None and explicit_mae_r < 0 else (
            mae_pct / sl_pct if mae_pct is not None and sl_pct else None)
        realized_r = explicit_realized_r if explicit_realized_r is not None and explicit_realized_r != 0 else (
            pnl_net / sl_pct if pnl_net is not None and sl_pct and pnl_net != 0 else None)
        exit_reason = str(meta.get("exit_reason") or meta.get("close_reason") or "")
        category = cls.classify_exit(exit_reason)
        raw_progress = _finite(meta.get("tp_progress_at_peak"))
        tp_progress = raw_progress if raw_progress is not None else (
            mfe_pct / tp_pct if mfe_pct is not None and tp_pct else None)
        raw_reached = _optional_bool(meta.get("tp_reached_at_peak"))
        tp_reached = raw_reached if raw_reached is not None else (
            mfe_pct >= tp_pct if mfe_pct is not None and tp_pct is not None else None)
        shadow = meta.get("shadow_rule_id")
        shadow_id = str(shadow).strip() if shadow not in (None, "") else None
        outcome = str(meta.get("outcome") or "UNKNOWN").upper()
        is_win = outcome == "WIN" if outcome in ("WIN", "LOSS") else (pnl_net is not None and pnl_net > 0)
        return cls(
            market=market, meta=meta, entry_time=cls._parse_dt(meta.get("position_entry_timestamp") or meta.get("timestamp")),
            outcome=outcome, is_win=is_win, pnl_booked=pnl_booked, pnl_net=pnl_net,
            pnl_source=pnl_source, costs_complete=costs_complete,
            confidence=cls._confidence(meta), direction=str(meta.get("direction") or "").upper(),
            entry_action=str(meta.get("entry_action") or "").upper(),
            exit_reason=exit_reason, exit_category=category,
            mfe_pct=mfe_pct, mae_pct=mae_pct, tp_pct=tp_pct, sl_pct=sl_pct,
            rr_ratio=_finite(meta.get("rr_ratio")), mfe_r=mfe_r, mae_r=mae_r, realized_r=realized_r,
            tp_progress_at_peak=tp_progress, tp_reached_at_peak=tp_reached,
            shadow_rule_id=shadow_id, updates=updates,
        )

    @staticmethod
    def _parse_dt(value: Any) -> datetime | None:
        if not value:
            return None
        try:
            parsed = datetime.fromisoformat(str(value))
        except ValueError:
            return None
        return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)

    @staticmethod
    def _confidence(meta: dict[str, Any]) -> str:
        raw = meta.get("entry_confidence") or meta.get("confidence")
        if raw is None or str(raw).strip() == "":
            return "UNKNOWN"
        try:
            number = float(raw)
        except (TypeError, ValueError):
            return str(raw).strip().upper()
        low = int(number // 10 * 10)
        return f"{low}-{low + 9}"

    @staticmethod
    def classify_exit(reason: str) -> str:
        lowered = reason.lower()
        if any(token in lowered for token in ("stop_loss", "stop loss", "stop-loss", "stop_loss_filled")):
            return "stop_loss"
        if any(token in lowered for token in ("take_profit", "take profit", "take-profit", "take_profit_filled")):
            return "take_profit"
        if any(token in lowered for token in ("analysis_signal", "close_confirmed", "close confirmed", "close by signal", "voluntary")):
            return "voluntary"
        if lowered.startswith("close"):
            return "voluntary"
        return "other"


class ExperienceEvaluator:
    @classmethod
    def split(cls, stores: list[MarketStore]) -> tuple[list[TradeRecord], list[dict[str, Any]], int]:
        trades: list[TradeRecord] = []
        updates: list[dict[str, Any]] = []
        skipped = 0
        for store in stores:
            updates_by_position: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for meta in store.experiences:
                if str(meta.get("outcome") or "").upper() == "UPDATE":
                    updates.append(meta)
                    key = meta.get("position_id") or meta.get("position_entry_trade_id")
                    if key:
                        updates_by_position[str(key)].append(meta)
            for meta in store.experiences:
                outcome = str(meta.get("outcome") or "").upper()
                if outcome == "UPDATE":
                    continue
                if _finite(meta.get("pnl_pct")) is None and _finite(meta.get("pnl_net_pct")) is None:
                    skipped += 1
                    continue
                key = meta.get("position_id") or meta.get("position_entry_trade_id")
                linked = tuple(sorted(
                    updates_by_position.get(str(key), []),
                    key=lambda item: str(item.get("timestamp") or ""),
                )) if key else ()
                trades.append(TradeRecord.from_metadata(store.info, meta, linked))
        trades.sort(key=lambda item: (item.entry_time is None, item.entry_time or datetime.min.replace(tzinfo=UTC)))
        return trades, updates, skipped

    @classmethod
    def summary(cls, records: list[TradeRecord]) -> dict[str, Any]:
        pnls = [record.pnl_net for record in records if record.pnl_net is not None]
        wins = sum(1 for record in records if record.is_win)
        mean_pnl = ReportMath.mean(pnls)
        return {
            "n": len(records),
            "pnl_n": len(pnls),
            "wins": wins,
            "win_rate": wins / len(records) if records else None,
            "win_rate_ci": ReportMath.wilson(wins, len(records)),
            "mean_pnl_pct": mean_pnl,
            "mean_pnl_ci": ReportMath.bootstrap_ci(pnls),
            "total_pnl_pct": sum(pnls) if pnls else None,
            "profit_factor": cls._profit_factor(pnls),
            "avg_win_pct": ReportMath.mean([value for value in pnls if value > 0]),
            "avg_loss_pct": ReportMath.mean([value for value in pnls if value < 0]),
            "expectancy_pct": mean_pnl,
            "mean_mfe_pct": ReportMath.mean([r.mfe_pct for r in records if r.mfe_pct is not None]),
            "mean_mae_pct": ReportMath.mean([r.mae_pct for r in records if r.mae_pct is not None]),
            "mean_mfe_r": ReportMath.mean([r.mfe_r for r in records if r.mfe_r is not None]),
            "mean_mae_r": ReportMath.mean([r.mae_r for r in records if r.mae_r is not None]),
            "mean_realized_r": ReportMath.mean([r.realized_r for r in records if r.realized_r is not None]),
            "mean_tp_progress": ReportMath.mean([r.tp_progress_at_peak for r in records if r.tp_progress_at_peak is not None]),
            "mean_rr": ReportMath.mean([r.rr_ratio for r in records if r.rr_ratio is not None]),
        }

    @staticmethod
    def _profit_factor(values: list[float]) -> float | None:
        gains = sum(value for value in values if value > 0)
        losses = sum(value for value in values if value < 0)
        return gains / abs(losses) if losses != 0 else None

    @staticmethod
    def capture(records: list[TradeRecord]) -> dict[str, Any]:
        values = [
            record.pnl_net / record.mfe_pct
            for record in records
            if record.pnl_net is not None and record.mfe_pct is not None and record.mfe_pct > 0
        ]
        buckets = Counter()
        for value in values:
            if value < 0:
                buckets["<0"] += 1
            elif value < 0.25:
                buckets["0-25%"] += 1
            elif value < 0.5:
                buckets["25-50%"] += 1
            elif value < 0.75:
                buckets["50-75%"] += 1
            elif value < 1.0:
                buckets["75-100%"] += 1
            else:
                buckets[">=100%"] += 1
        return {"n": len(values), "mean": ReportMath.mean(values), "median": ReportMath.median(values), "buckets": dict(buckets)}

    @staticmethod
    def numeric_bucket(label: str) -> int:
        try:
            return int(label.split("-")[0])
        except (ValueError, IndexError):
            return 0

    @staticmethod
    def confidence_rows(records: list[TradeRecord]) -> list[dict[str, Any]]:
        groups: dict[str, list[TradeRecord]] = defaultdict(list)
        for record in records:
            groups[record.confidence].append(record)
        rows = []
        for label, group in groups.items():
            summary = ExperienceEvaluator.summary(group)
            rows.append({"bucket": label, **summary})
        order = {"HIGH": 0, "MEDIUM": 1, "LOW": 2, "UNKNOWN": 3}
        rows.sort(key=lambda row: (order.get(row["bucket"], 4), -ExperienceEvaluator.numeric_bucket(row["bucket"]), row["bucket"]))
        return rows

    @staticmethod
    def confidence_notes(rows: list[dict[str, Any]]) -> list[str]:
        ranked = [row for row in rows if row["win_rate"] is not None and row["n"] >= MIN_BUCKET_SAMPLE]
        notes = []
        for higher, lower in itertools.pairwise(ranked):
            if higher["win_rate"] < lower["win_rate"]:
                notes.append(
                    f"inwersja: {higher['bucket']} ma win rate {higher['win_rate'] * 100:.1f}% "
                    f"niżej niż {lower['bucket']} {lower['win_rate'] * 100:.1f}%"
                )
        return notes

    @staticmethod
    def tp_metrics(records: list[TradeRecord]) -> dict[str, Any]:
        measured = [r for r in records if r.tp_pct is not None and r.tp_progress_at_peak is not None]
        reached = [r for r in measured if r.tp_reached_at_peak is True]
        overshoot = []
        unreached = []
        for record in measured:
            progress = record.tp_progress_at_peak
            if progress is None:
                continue
            if record.exit_category != "take_profit" and progress >= TP_OVERSHOOT_RATIO:
                overshoot.append(record)
            if record.exit_category in ("stop_loss", "voluntary") and progress < 1.0:
                unreached.append(record)
        excesses = [
            record.mfe_pct - record.tp_pct for record in overshoot
            if record.mfe_pct is not None and record.tp_pct is not None
        ]
        shortfalls = [
            record.tp_pct - record.mfe_pct for record in unreached
            if record.tp_pct is not None and record.mfe_pct is not None
        ]
        progresses = [record.tp_progress_at_peak for record in measured if record.tp_progress_at_peak is not None]
        return {
            "total": len(records),
            "measured": len(measured),
            "tp_hit": sum(1 for r in records if r.exit_category == "take_profit"),
            "tp_reached_at_peak": len(reached),
            "tp_reached_rate": len(reached) / len(measured) if measured else None,
            "tp_overshoot": len(overshoot),
            "tp_overshoot_excess_pct": ReportMath.mean(excesses),
            "tp_unreached": len(unreached),
            "tp_unreached_shortfall_pct": ReportMath.mean(shortfalls),
            "mean_tp_pct": ReportMath.mean([r.tp_pct for r in records if r.tp_pct is not None]),
            "mean_tp_progress": ReportMath.mean(progresses),
            "target_quality_measured": len(measured),
        }

    @staticmethod
    def exit_rows(records: list[TradeRecord]) -> list[dict[str, Any]]:
        rows = []
        for category in CATEGORY_ORDER:
            group = [record for record in records if record.exit_category == category]
            if not group and category != "voluntary":
                continue
            rows.append({"category": category, **ExperienceEvaluator.summary(group), "capture": ExperienceEvaluator.capture(group)})
        return rows

    @classmethod
    def patterns(cls, records: list[TradeRecord]) -> list[dict[str, Any]]:
        definitions = (
            ("voluntary_exit_left_mfe", "dobrowolne wyjście z zostawionym MFE", cls._pattern_voluntary, "pct"),
            ("tp_too_close", "MFE przekracza TP >=25% przy wyjściu innym niż take_profit", cls._pattern_tp_close, "pct"),
            ("tp_unreached", "cel nieosiągnięty: MFE < TP przy stopie lub wyjściu dobrowolnym", cls._pattern_tp_unreached, "pct"),
            ("stop_after_profit", "stop trafiony po osiągnięciu >=1R MFE", cls._pattern_stop_after_profit, "r"),
            ("entry_action_direction_mismatch", "entry_action niezgodne z direction", cls._pattern_mismatch, "none"),
        )
        result = []
        for pattern_id, label, check, unit in definitions:
            eligible = 0
            hits: list[tuple[TradeRecord, float]] = []
            for record in records:
                is_eligible, is_hit, magnitude = check(record)
                if not is_eligible:
                    continue
                eligible += 1
                if is_hit:
                    hits.append((record, magnitude or 0.0))
            result.append({
                "id": pattern_id,
                "label": label,
                "n": len(hits),
                "eligible": eligible,
                "repeated": len(hits) >= 2,
                "unit": unit,
                "magnitude_sum": sum(magnitude for _record, magnitude in hits) or None,
                "markets": dict(Counter(record.market.market_id for record, _ in hits)),
                "examples": [
                    f"{record.market.pair} {record.entry_time.isoformat() if record.entry_time else 'brak czasu'} "
                    f"pnl={ReportMath.fmt(record.pnl_net, 2, True)}%"
                    for record, _magnitude in hits[:3]
                ],
            })
        return result

    @staticmethod
    def _pattern_voluntary(record: TradeRecord) -> tuple[bool, bool, float | None]:
        if record.exit_category != "voluntary" or record.mfe_pct is None or record.pnl_net is None:
            return False, False, None
        missed = record.mfe_pct - record.pnl_net
        return True, missed >= MIN_MISSED_PCT, missed if missed >= MIN_MISSED_PCT else 0.0

    @staticmethod
    def _pattern_tp_close(record: TradeRecord) -> tuple[bool, bool, float | None]:
        if record.tp_pct is None or record.tp_progress_at_peak is None:
            return False, False, None
        hit = record.exit_category != "take_profit" and record.tp_progress_at_peak >= TP_OVERSHOOT_RATIO
        excess = record.mfe_pct - record.tp_pct if record.mfe_pct is not None else None
        return True, hit, excess if hit else 0.0

    @staticmethod
    def _pattern_tp_unreached(record: TradeRecord) -> tuple[bool, bool, float | None]:
        if record.tp_pct is None or record.mfe_pct is None or record.tp_progress_at_peak is None:
            return False, False, None
        if record.exit_category not in ("stop_loss", "voluntary"):
            return False, False, None
        hit = record.tp_progress_at_peak < 1.0
        return True, hit, (record.tp_pct - record.mfe_pct) if hit else 0.0

    @staticmethod
    def _pattern_stop_after_profit(record: TradeRecord) -> tuple[bool, bool, float | None]:
        if record.exit_category != "stop_loss" or record.mfe_r is None:
            return False, False, None
        return True, record.mfe_r >= 1.0, record.mfe_r if record.mfe_r >= 1.0 else 0.0

    @staticmethod
    def _pattern_mismatch(record: TradeRecord) -> tuple[bool, bool, float | None]:
        if not record.entry_action or not record.direction:
            return False, False, None
        expected = "LONG" if record.entry_action in ("BUY", "LONG") else "SHORT" if record.entry_action in ("SELL", "SHORT") else ""
        if not expected:
            return False, False, None
        return True, expected != record.direction, 0.0


class PolicyMetrics:
    @classmethod
    def build(cls, trades: list[TradeRecord], updates: list[dict[str, Any]]) -> dict[str, Any]:
        tests = []
        for source_field in ("entry_source", "exit_source", "sl_source", "tp_source"):
            counts = Counter(str(t.meta.get(source_field) or "missing") for t in trades)
            tests.append({"field": source_field, "values": dict(counts)})
        update_actions = Counter(str(item.get("action_type") or "unknown") for item in updates)
        policy_sources = Counter(str(item.get("policy_source") or "missing") for item in updates)
        policy_allowed = Counter(str(item.get("policy_allowed")) for item in updates)
        tightening = Counter(str(item.get("is_tightening")) for item in updates)
        with_updates = [t for t in trades if t.updates]
        without_updates = [t for t in trades if not t.updates]
        policy_versions = Counter(str(t.meta.get("policy_version") or "legacy") for t in trades)
        cap_trades = [t for t in trades if t.meta.get("tp_cap_category") not in (None, "")]
        lock_trades = []
        for trade in trades:
            count = _finite(trade.meta.get("profit_lock_count"))
            if count is not None and count > 0:
                lock_trades.append(trade)
        return {
            "source_values": tests,
            "updates": {
                "count": len(updates),
                "action_counts": dict(update_actions),
                "policy_source_counts": dict(policy_sources),
                "policy_allowed_counts": dict(policy_allowed),
                "is_tightening_counts": dict(tightening),
            },
            "with_updates": {"summary": ExperienceEvaluator.summary(with_updates), "capture": ExperienceEvaluator.capture(with_updates)},
            "without_updates": {"summary": ExperienceEvaluator.summary(without_updates), "capture": ExperienceEvaluator.capture(without_updates)},
            "policy_versions": dict(policy_versions),
            "tp_cap_trades": ExperienceEvaluator.summary(cap_trades),
            "profit_lock_trades": ExperienceEvaluator.summary(lock_trades),
            "policy_version_groups": cls._groups(trades, "policy_version"),
            "exit_source_groups": cls._groups(trades, "exit_source"),
            "observational": True,
        }

    @staticmethod
    def _groups(trades: list[TradeRecord], field_name: str) -> list[dict[str, Any]]:
        groups: dict[str, list[TradeRecord]] = defaultdict(list)
        for trade in trades:
            groups[str(trade.meta.get(field_name) or "missing")].append(trade)
        return [{"value": key, **ExperienceEvaluator.summary(group)} for key, group in sorted(groups.items())]


class ShadowEvaluator:
    @classmethod
    def build(cls, trades: list[TradeRecord]) -> dict[str, Any]:
        groups: dict[tuple[str, str], list[TradeRecord]] = defaultdict(list)
        for trade in trades:
            if trade.shadow_rule_id:
                groups[(trade.market.market_id, trade.shadow_rule_id)].append(trade)
        rules = []
        for (market_id, rule_id), group in sorted(groups.items()):
            market = group[0].market
            rule = market.rules.get(rule_id, {})
            created_at = TradeRecord._parse_dt(rule.get("created_at") or rule.get("timestamp"))
            later = [t for t in group if created_at is None or (t.entry_time is not None and t.entry_time > created_at)]
            used = []
            pnls: list[float] = []
            for trade in later:
                if trade.pnl_net is not None:
                    used.append(trade)
                    pnls.append(trade.pnl_net)
            effects = [-value for value in pnls]
            avoided = sum(-value for value in pnls if value < 0)
            missed = sum(value for value in pnls if value > 0)
            net = sum(effects)
            cost_complete = all(t.pnl_source == "pnl_net_pct" and t.costs_complete is True for t in used) if used else False
            partial_costs = any(t.costs_complete is False for t in used)
            ci_total = ReportMath.bootstrap_ci(effects, total=True)
            ci_mean = ReportMath.bootstrap_ci(effects)
            status = cls._status(len(used), cost_complete, partial_costs, ci_total, created_at is not None)
            used_times = [t.entry_time for t in used if t.entry_time is not None]
            rules.append({
                "market_id": market_id, "pair": market.pair, "timeframe": market.timeframe,
                "rule_id": rule_id, "rule_type": rule.get("rule_type"), "rule_created_at": created_at.isoformat() if created_at else None,
                "n_total": len(group), "n_later": len(later), "n_before_rule": len(group) - len(later), "n_used": len(used),
                "with_block_pct": 0.0 if used else None,
                "without_block_pct": sum(pnls) if used else None,
                "avoided_losses_pct": avoided if used else None,
                "missed_gains_pct": missed if used else None,
                "net_block_effect_pct": net if used else None,
                "net_block_effect_ci95_pct": ci_total,
                "mean_block_effect_pct": ReportMath.mean(effects),
                "mean_block_effect_ci95_pct": ci_mean,
                "cost_basis_complete": cost_complete,
                "partial_costs": partial_costs,
                "window_start": min(used_times).isoformat() if used_times else None,
                "window_end": max(used_times).isoformat() if used_times else None,
                "status": status,
                "later_data_verified": created_at is not None,
                "records": [
                    {"entry_time": t.entry_time.isoformat() if t.entry_time else None, "pnl_net_pct": t.pnl_net, "costs_complete": t.costs_complete}
                    for t in used
                ],
            })
        return {
            "records": len(trades),
            "with_shadow": sum(1 for t in trades if t.shadow_rule_id),
            "rules": rules,
            "min_sample": MIN_SHADOW_SAMPLE,
            "later_data_rule": "entry_time > rule.created_at/timestamp; otherwise rule metadata is missing and all shadow records are shown",
            "alternative_available": bool(groups),
        }

    @staticmethod
    def _status(
        n: int, cost_complete: bool, partial_costs: bool, ci_total: list[float] | None, rule_created_known: bool
    ) -> str:
        if n < MIN_SHADOW_SAMPLE:
            return "insufficient_sample"
        if not cost_complete:
            return "costs_incomplete" if partial_costs else "costs_unverified"
        if not rule_created_known:
            return "rule_metadata_missing"
        if ci_total is not None and ci_total[0] > 0:
            return "positive"
        if ci_total is not None and ci_total[1] < 0:
            return "negative"
        return "inconclusive"


class RecommendationBuilder:
    @classmethod
    def build(cls, data: dict[str, Any]) -> list[str]:
        recommendations: list[str] = []
        shadow = data["shadow"]
        if not shadow["with_shadow"]:
            recommendations.append(
                "Brak rekordów z shadow_rule_id: nie ma podstaw do oceny hipotetycznej blokady; zbieraj dane z pola shadow_rule_id (min. "
                f"{MIN_SHADOW_SAMPLE} zamkniętych transakcji z pełnymi kosztami)."
            )
        for row in shadow["rules"]:
            rule_label = f"{row['pair']} {row['timeframe']} {row['rule_id']}"
            if row["status"] == "positive":
                recommendations.append(
                    f"Do rozważenia (obserwacyjnie, bez autoaktywacji): shadow_rule_id {rule_label} blokowałoby "
                    f"wynik {row['without_block_pct']:+.2f} pp na n={row['n_used']} (95% CI efektu {ReportMath.fmt_ci(row['net_block_effect_ci95_pct'])})."
                )
            elif row["status"] == "negative":
                recommendations.append(
                    f"Nie blokować na tej próbce: shadow_rule_id {rule_label} dawałoby efekt {row['net_block_effect_pct']:+.2f} pp "
                    f"(95% CI {ReportMath.fmt_ci(row['net_block_effect_ci95_pct'])})."
                )
            elif row["status"] in ("costs_incomplete", "costs_unverified"):
                recommendations.append(
                    f"Wstrzymaj decyzję (bez autoaktywacji): shadow_rule_id {rule_label} nie ma pełnych kosztów "
                    f"(pnl_costs_complete=True); n={row['n_used']}."
                )
            elif row["status"] == "insufficient_sample":
                recommendations.append(
                    f"Za mała próbka shadow_rule_id {rule_label}: n={row['n_used']}, potrzeba >= {MIN_SHADOW_SAMPLE}."
                )
            elif row["status"] == "rule_metadata_missing":
                recommendations.append(
                    f"Wstrzymaj decyzję (bez autoaktywacji): shadow_rule_id {rule_label} nie ma created_at/timestamp reguły, "
                    "więc nie da się potwierdzić walidacji na późniejszych danych."
                )
            else:
                recommendations.append(
                    f"Niepewny wynik shadow_rule_id {rule_label}: {ReportMath.fmt_ci(row['net_block_effect_ci95_pct'])}; zbieraj dalsze dane."
                )
        for pattern in data["patterns"]:
            if pattern["repeated"]:
                recommendations.append(
                    f"Powtarzalny wzorzec do przeglądu (obserwacyjnie, bez kontrfaktu): {pattern['label']} "
                    f"n={pattern['n']}/{pattern['eligible']}."
                )
        if data["confidence_notes"]:
            recommendations.append("Kalibracja confidence: " + "; ".join(data["confidence_notes"]) + ".")
        if any(row["costs_complete"] is not True for row in data["scope"]["cost_rows"]):
            recommendations.append(
                "Część doświadczeń to stare pnl_pct bez pnl_costs_complete; przed decyzją o polityce zbierz v1 z pnl_net_pct."
            )
        recommendations.append("Rekomendacje są obserwacyjne; raport niczego nie aktywuje i nie zmienia konfiguracji.")
        return recommendations

class EvaluationReport:
    TRACKED_FIELDS = (
        "policy_version", "entry_source", "sl_source", "tp_source", "exit_source", "shadow_rule_id",
        "exit_reason", "original_sl", "original_tp", "effective_sl", "effective_tp", "sl_change",
        "tp_cap_category", "tp_cap_atr_multiple", "profit_lock_tier", "profit_lock_count",
        "mfe_r", "mae_r", "realized_r", "pnl_net_pct", "pnl_net_quote", "pnl_currency",
        "pnl_costs_complete", "pnl_gross_pct", "tp_progress_at_peak", "tp_reached_at_peak",
    )
    UPDATE_FIELDS = ("action_type", "policy_source", "policy_allowed", "is_tightening", "sl_change", "tp_change")

    def __init__(self, stores: list[MarketStore]):
        self.stores = stores
        self.trades, self.updates, self.skipped = ExperienceEvaluator.split(stores)
        self._data: dict[str, Any] | None = None

    @classmethod
    def load(cls, root: Path, selector: str | None = None) -> EvaluationReport:
        return cls(BrainMarketLoader.load(root, selector))

    def data(self) -> dict[str, Any]:
        if self._data is None:
            self._data = self._build()
        return self._data

    @staticmethod
    def _present(meta: dict[str, Any], key: str) -> bool:
        value = meta.get(key)
        return value is not None and value != ""

    @classmethod
    def _coverage(cls, rows: list[dict[str, Any]], fields: tuple[str, ...]) -> dict[str, int]:
        return {key: sum(1 for meta in rows if cls._present(meta, key)) for key in fields}

    def _build(self) -> dict[str, Any]:
        trades = self.trades
        times = [trade.entry_time for trade in trades if trade.entry_time is not None]
        scope = {
            "markets": len(self.stores),
            "trade_experiences": len(trades),
            "update_experiences": len(self.updates),
            "skipped_trade_rows": self.skipped,
            "window": [min(times).isoformat(), max(times).isoformat()] if times else None,
            "pnl_source_counts": dict(Counter(trade.pnl_source for trade in trades)),
            "costs_complete_counts": dict(Counter(str(trade.costs_complete) for trade in trades)),
            "coverage": self._coverage([trade.meta for trade in trades], self.TRACKED_FIELDS),
            "update_coverage": self._coverage(self.updates, self.UPDATE_FIELDS),
            "cost_rows": [{"pnl_source": trade.pnl_source, "costs_complete": trade.costs_complete} for trade in trades],
        }
        overall = ExperienceEvaluator.summary(trades)
        market_rows = []
        for store in self.stores:
            group = [trade for trade in trades if trade.market.market_id == store.info.market_id]
            market_rows.append({
                "market_id": store.info.market_id, "pair": store.info.pair, "timeframe": store.info.timeframe,
                "exchange": store.info.exchange, "provider": store.info.provider,
                **ExperienceEvaluator.summary(group),
            })
        confidence = ExperienceEvaluator.confidence_rows(trades)
        confidence_notes = ExperienceEvaluator.confidence_notes(confidence)
        entry_quality = self._entry_quality(trades)
        policy = PolicyMetrics.build(trades, self.updates)
        shadow = ShadowEvaluator.build(trades)
        patterns = ExperienceEvaluator.patterns(trades)
        data = {
            "generated_at": datetime.now(UTC).isoformat(),
            "scope": scope,
            "overall": overall,
            "markets": market_rows,
            "entry_quality": entry_quality,
            "confidence": confidence,
            "confidence_notes": confidence_notes,
            "tp": ExperienceEvaluator.tp_metrics(trades),
            "exits": ExperienceEvaluator.exit_rows(trades),
            "mfe_capture": ExperienceEvaluator.capture(trades),
            "patterns": patterns,
            "policy": policy,
            "shadow": shadow,
        }
        data["recommendations"] = RecommendationBuilder.build(data)
        return data

    @staticmethod
    def _entry_quality(records: list[TradeRecord]) -> dict[str, Any]:
        mfe_r = [record.mfe_r for record in records if record.mfe_r is not None]
        mae_r = [record.mae_r for record in records if record.mae_r is not None]
        directions: dict[str, list[TradeRecord]] = defaultdict(list)
        for record in records:
            directions[record.direction or "UNKNOWN"].append(record)
        return {
            "mfe_r_measured": len(mfe_r),
            "mfe_r_ge_1": sum(1 for value in mfe_r if value >= 1.0),
            "mae_r_measured": len(mae_r),
            "mae_r_le_minus_1": sum(1 for value in mae_r if value <= -1.0),
            "directions": [{"direction": key, **ExperienceEvaluator.summary(group)} for key, group in sorted(directions.items())],
        }

    def markdown(self) -> str:
        data = self.data()
        scope = data["scope"]
        lines = ["# Raport offline z doświadczeń tradingowych", ""]
        lines.append(f"Wygenerowano: {data['generated_at']}")
        window = scope["window"]
        lines.append(
            f"Zakres: rynki {scope['markets']}, transakcje {scope['trade_experiences']}, "
            f"aktualizacje {scope['update_experiences']}, pominięte bez PnL {scope['skipped_trade_rows']}; "
            f"okno wejść {window[0] + ' .. ' + window[1] if window else '-'}."
        )
        lines.append(f"PnL: {scope['pnl_source_counts']}; pnl_costs_complete: {scope['costs_complete_counts']}.")
        lines.append(
            "Raport jest obserwacyjny. Poza porównaniem shadow_rule_id (blokada = brak transakcji, "
            "wynik 0) nie ma tu kontrfaktu; wyniki nie dowodzą wpływu LLM ani polityki."
        )
        coverage = scope["coverage"]
        lines.append("Pokrycie pól v1: " + ", ".join(f"{key}={value}" for key, value in coverage.items() if value) + ".")
        update_coverage = scope["update_coverage"]
        lines.append("Pokrycie aktualizacji: " + ", ".join(f"{key}={value}" for key, value in update_coverage.items() if value) + ".")
        lines.append("")
        self._render_results(lines, data)
        self._render_confidence(lines, data)
        self._render_tp(lines, data)
        self._render_policy(lines, data)
        self._render_exits(lines, data)
        self._render_patterns(lines, data)
        self._render_shadow(lines, data)
        self._render_recommendations(lines, data)
        return "\n".join(lines) + "\n"

    @staticmethod
    def _row_cells(row: dict[str, Any]) -> list[str]:
        return [
            str(row["n"]), str(row["wins"]),
            f"{ReportMath.fmt((row['win_rate'] or 0) * 100, 1)}% {ReportMath.fmt_ci(row['win_rate_ci'], percent=True)}",
            ReportMath.fmt(row["mean_pnl_pct"], 2, True), ReportMath.fmt(row["total_pnl_pct"], 2, True),
            ReportMath.fmt(row["profit_factor"], 2), ReportMath.fmt(row["mean_mfe_r"], 2),
            ReportMath.fmt(row["mean_mae_r"], 2), ReportMath.fmt(row["mean_realized_r"], 2),
        ]

    @classmethod
    def _render_results(cls, lines: list[str], data: dict[str, Any]) -> None:
        lines.extend([
            "## 1. Wynik i jakość wejścia", "",
            "| Rynek | n | W | win% [95% CI] | śr. PnL% | suma PnL% | PF | śr. MFE R | śr. MAE R | śr. realized R |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        overall = data["overall"]
        lines.append("| ŁĄCZNIE | " + " | ".join(cls._row_cells(overall)) + " |")
        for row in data["markets"]:
            label = f"{row['pair']} {row['timeframe']} ({row['exchange']}/{row['provider']})"
            lines.append(f"| {label} | " + " | ".join(cls._row_cells(row)) + " |")
        quality = data["entry_quality"]
        lines.append(
            f"Jakość wejścia: MFE R zmierzone {quality['mfe_r_measured']}, w tym MFE>=1R {quality['mfe_r_ge_1']}; "
            f"MAE R zmierzone {quality['mae_r_measured']}, w tym MAE<=-1R {quality['mae_r_le_minus_1']}."
        )
        for row in quality["directions"]:
            lines.append(
                f"- {row['direction']}: n={row['n']}, win%={ReportMath.fmt((row['win_rate'] or 0) * 100, 1)}% "
                f"{ReportMath.fmt_ci(row['win_rate_ci'], percent=True)}, śr. PnL%={ReportMath.fmt(row['mean_pnl_pct'], 2, True)}."
            )
        lines.append("")

    @classmethod
    def _render_confidence(cls, lines: list[str], data: dict[str, Any]) -> None:
        lines.extend([
            "## 2. Kalibracja confidence", "",
            "Brak numerycznego p_win; kalibracja jest porządkowa według zapisanej etykiety confidence.", "",
            "| Bucket | n | W | win% [95% CI] | śr. PnL% | śr. MFE% | śr. MAE% | śr. realized R |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for row in data["confidence"]:
            lines.append(
                f"| {row['bucket']} | {row['n']} | {row['wins']} | "
                f"{ReportMath.fmt((row['win_rate'] or 0) * 100, 1)}% {ReportMath.fmt_ci(row['win_rate_ci'], percent=True)} | "
                f"{ReportMath.fmt(row['mean_pnl_pct'], 2, True)} | {ReportMath.fmt(row['mean_mfe_pct'], 2)} | "
                f"{ReportMath.fmt(row['mean_mae_pct'], 2)} | {ReportMath.fmt(row['mean_realized_r'], 2)} |"
            )
        if data["confidence_notes"]:
            lines.append("Uwagi kalibracji: " + "; ".join(data["confidence_notes"]) + ".")
        else:
            lines.append(f"Brak wykrytej inwersji przy n>={MIN_BUCKET_SAMPLE} na dostępnych danych.")
        lines.append("")

    @classmethod
    def _render_tp(cls, lines: list[str], data: dict[str, Any]) -> None:
        tp = data["tp"]
        lines.extend([
            "## 3. Jakość TP / celu", "",
            (
                f"TP zmierzone przez MFE: {tp['measured']}/{tp['total']}; trafione take_profit: {tp['tp_hit']}; "
                f"TP osiągnięte w MFE: {tp['tp_reached_at_peak']} "
                f"({ReportMath.fmt((tp['tp_reached_rate'] or 0) * 100, 1)}% zmierzonych)."
            ),
            (
                f"TP zbyt blisko (MFE >= {TP_OVERSHOOT_RATIO:.2f}*TP, wyjście inne niż take_profit): {tp['tp_overshoot']}, "
                f"średni nadmiar {ReportMath.fmt(tp['tp_overshoot_excess_pct'], 2)} pp; "
                f"TP nieosiągnięty (MFE < TP, stop/dobrowolne): {tp['tp_unreached']}, "
                f"średni niedobór {ReportMath.fmt(tp['tp_unreached_shortfall_pct'], 2)} pp."
            ),
            (
                f"Średnie TP: {ReportMath.fmt(tp['mean_tp_pct'], 2)}%, średni postęp do TP: "
                f"{ReportMath.fmt(tp['mean_tp_progress'], 2)}."
            ),
            "",
        ])

    @classmethod
    def _render_policy(cls, lines: list[str], data: dict[str, Any]) -> None:
        policy = data["policy"]
        lines.extend([
            "## 4. Zarządzanie pozycją i polityka", "",
            (
                f"Aktualizacje: {policy['updates']['count']}; akcje {policy['updates']['action_counts']}; "
                f"policy_source {policy['updates']['policy_source_counts']}; "
                f"policy_allowed {policy['updates']['policy_allowed_counts']}; "
                f"is_tightening {policy['updates']['is_tightening_counts']}."
            ),
            (
                f"Wersje polityki: {policy['policy_versions']}; trade z tp_cap: {policy['tp_cap_trades']['n']}; "
                f"trade z profit_lock: {policy['profit_lock_trades']['n']}."
            ),
            "Źródła decyzji: " + ", ".join(f"{item['field']}={item['values']}" for item in policy["source_values"]) + ".",
            "| Grupa | n | win% [95% CI] | śr. PnL% | capture śr. |",
            "|---|---:|---:|---:|---:|",
        ])
        for label, item in (("z aktualizacjami", policy["with_updates"]), ("bez aktualizacji", policy["without_updates"])):
            summary = item["summary"]
            lines.append(
                f"| {label} | {summary['n']} | {ReportMath.fmt((summary['win_rate'] or 0) * 100, 1)}% "
                f"{ReportMath.fmt_ci(summary['win_rate_ci'], percent=True)} | {ReportMath.fmt(summary['mean_pnl_pct'], 2, True)} | "
                f"{ReportMath.fmt(item['capture']['mean'], 2)} |"
            )
        for title, groups in (("policy_version", policy["policy_version_groups"]), ("exit_source", policy["exit_source_groups"])):
            lines.append(f"Grupy {title}: " + ", ".join(
                f"{g['value']}: n={g['n']}, win%={ReportMath.fmt((g['win_rate'] or 0) * 100, 1)}%" for g in groups
            ) + ".")
        shadow = data["shadow"]
        if shadow["alternative_available"]:
            lines.append("Alternatywa polityki: blokada shadow_rule_id jest policzalna w sekcji 7 (wynik z blokadą = 0).")
        else:
            lines.append("Alternatywa polityki: brak rekordów shadow_rule_id; inne alternatywy ścieżkowe są niepoliczalne, "
                         "bo doświadczenia mają tylko MFE/MAE i wynik bez ścieżki po wyjściu.")
        lines.append("Wpływ polityki jest porównaniem obserwacyjnym grup z zapisanych pól; bez kontrfaktu nie jest przyczynowy.")
        lines.append("")

    @classmethod
    def _render_exits(cls, lines: list[str], data: dict[str, Any]) -> None:
        lines.extend([
            "## 5. Wyjścia i MFE capture", "",
            "| Kategoria | n | W | win% [95% CI] | śr. PnL% | śr. MFE% | śr. MAE% | capture śr. | capture med. |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for row in data["exits"]:
            lines.append(
                f"| {row['category']} | {row['n']} | {row['wins']} | "
                f"{ReportMath.fmt((row['win_rate'] or 0) * 100, 1)}% {ReportMath.fmt_ci(row['win_rate_ci'], percent=True)} | "
                f"{ReportMath.fmt(row['mean_pnl_pct'], 2, True)} | {ReportMath.fmt(row['mean_mfe_pct'], 2)} | "
                f"{ReportMath.fmt(row['mean_mae_pct'], 2)} | {ReportMath.fmt(row['capture']['mean'], 2)} | "
                f"{ReportMath.fmt(row['capture']['median'], 2)} |"
            )
        capture = data["mfe_capture"]
        lines.append(f"MFE capture łącznie: zmierzone {capture['n']}; średnia {ReportMath.fmt(capture['mean'], 2)}; "
                     f"mediana {ReportMath.fmt(capture['median'], 2)}; koszyki {capture['buckets']}.")
        lines.append("")

    @classmethod
    def _render_patterns(cls, lines: list[str], data: dict[str, Any]) -> None:
        lines.extend([
            "## 6. Powtarzalne wzorce błędów decyzji dobrowolnych", "",
            "| Wzorzec | n/m | suma | powtarzalny | przykłady |",
            "|---|---:|---:|---|---|",
        ])
        any_eligible = False
        for pattern in data["patterns"]:
            if pattern["eligible"] == 0:
                continue
            any_eligible = True
            magnitude = pattern["magnitude_sum"]
            if pattern["unit"] == "pct":
                total = f"{ReportMath.fmt(magnitude, 2)} pp"
            elif pattern["unit"] == "r":
                total = f"{ReportMath.fmt(magnitude, 2)} R"
            else:
                total = "-"
            lines.append(
                f"| {pattern['label']} | {pattern['n']}/{pattern['eligible']} | {total} | "
                f"{'tak' if pattern['repeated'] else 'nie'} | {'; '.join(pattern['examples'])} |"
            )
        if not any_eligible:
            lines.append("Brak wzorca z dostępnymi danymi.")
        lines.append("")

    @classmethod
    def _render_shadow(cls, lines: list[str], data: dict[str, Any]) -> None:
        shadow = data["shadow"]
        lines.extend(["## 7. shadow_rule_id: hipotetyczna blokada", ""])
        if not shadow["with_shadow"]:
            lines.append(
                "Brak transakcji z shadow_rule_id w doświadczeniach. Nie da się zmierzyć wyniku z blokadą ani "
                "unikniętych strat/pominiętych zysków; to nie jest wynik zerowy."
            )
            lines.append("")
            return
        lines.extend([
            "| Rynek | reguła | utworzona | n po regule (przed) | z blokadą | bez blokady | uniknięte straty | pominięte zyski | efekt netto | 95% CI efektu | koszty | status |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---|---|---|",
        ])
        status_pl = {
            "positive": "pozytywny", "negative": "negatywny", "inconclusive": "niepewny",
            "insufficient_sample": "za mała próbka", "costs_incomplete": "niepełne koszty",
            "costs_unverified": "brak weryfikacji kosztów", "rule_metadata_missing": "brak created_at reguły",
        }
        for row in shadow["rules"]:
            lines.append(
                f"| {row['pair']} {row['timeframe']} | {row['rule_id']} | {row['rule_created_at'] or '-'} | "
                f"{row['n_later']} ({row['n_before_rule']}) | {ReportMath.fmt(row['with_block_pct'], 2, True)} | "
                f"{ReportMath.fmt(row['without_block_pct'], 2, True)} | {ReportMath.fmt(row['avoided_losses_pct'], 2, True)} | "
                f"{ReportMath.fmt(row['missed_gains_pct'], 2, True)} | {ReportMath.fmt(row['net_block_effect_pct'], 2, True)} | "
                f"{ReportMath.fmt_ci(row['net_block_effect_ci95_pct'])} | {row['cost_basis_complete']} | "
                f"{status_pl.get(row['status'], row['status'])} |"
            )
        lines.append("Walidacja na późniejszych danych: rekordy po rule_created_at; minimalna próba "
                     f"{shadow['min_sample']}; pełny koszt tylko przy pnl_net_pct i pnl_costs_complete=True. "
                     "Efekt netto = wynik z blokadą minus bez blokady (blokada daje 0).")
        lines.append("")

    @classmethod
    def _render_recommendations(cls, lines: list[str], data: dict[str, Any]) -> None:
        lines.extend(["## 8. Rekomendacje (bez autoaktywacji)", ""])
        for recommendation in data["recommendations"]:
            lines.append(f"- {recommendation}")
        lines.append("")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Offline evaluation of stored trading experiences. Read-only; no LLM, no config changes."
    )
    parser.add_argument("--root", type=Path, default=REPO_ROOT / "data", help="data root with markets/")
    parser.add_argument("--market", default=None, help="market id prefix or pair (e.g. BTC/USDC)")
    parser.add_argument("--out", type=Path, default=None, help="write Markdown report")
    parser.add_argument("--json-out", type=Path, default=None, help="write report data as JSON")
    args = parser.parse_args(argv)
    stores = BrainMarketLoader.load(args.root, args.market)
    if not stores:
        print(f"Brak magazynów doświadczeń w {args.root}", file=sys.stderr)
        return 1
    report = EvaluationReport(stores)
    markdown = report.markdown()
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(markdown, encoding="utf-8")
    else:
        print(markdown, end="")
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report.data(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
