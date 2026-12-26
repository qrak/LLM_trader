from __future__ import annotations

import argparse
import hashlib
import logging
import sqlite3
import sys
import tempfile
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import chromadb
from chromadb.config import Settings

from scripts.market_paths import MarketPaths
from src.logger.logger import Logger
from src.trading.brain_exit_profiles import ExitProfileResolver
from src.trading.brain_patterns import TradePatternAnalyzer
from src.trading.brain_reflection import BrainReflectionEngine
from src.trading.data_models import ExitExecutionContext
from src.trading.vector_memory import VectorMemoryService
from src.trading.vector_memory_rules import VectorMemoryRulesMixin
from src.utils.timeframe_validator import TimeframeValidator

AVAILABLE_COLLECTIONS = ("trading_experiences", "semantic_rules")
PLACEHOLDER_VECTOR = [1.0] + [0.0] * 767
DELTA_RULE_FIELDS = (
    "active",
    "rule_type",
    "source_pattern",
    "exit_profile_key",
    "support_count",
    "wins",
    "losses",
    "win_rate",
    "expectancy_pct",
    "evidence_method",
    "evidence_p_value",
    "evidence_alpha",
    "evidence_baseline_win_rate",
    "evidence_tested_at",
)


@dataclass(frozen=True, slots=True)
class StoredEntry:
    entry_id: str
    document: str
    metadata: dict[str, Any]


@dataclass(frozen=True, slots=True)
class RuleChange:
    rule_id: str
    changed_fields: dict[str, tuple[Any, Any]]


class ReadOnlyBrainStore:
    def __init__(self, brain_dir: Path) -> None:
        self.brain_dir = Path(brain_dir)

    @property
    def database(self) -> Path:
        return self.brain_dir / "chroma.sqlite3"

    def fingerprint(self) -> str:
        digest = hashlib.sha256()
        files = sorted(path for path in self.brain_dir.rglob("*") if path.is_file())
        for path in files:
            digest.update(path.relative_to(self.brain_dir).as_posix().encode())
            digest.update(path.read_bytes())
        return digest.hexdigest()

    def entries(self, collection_name: str) -> list[StoredEntry]:
        if not self.database.is_file():
            return []
        with closing(self._connect_ro()) as connection:
            rows = connection.execute(
                "SELECT e.embedding_id, em.key, em.string_value, em.int_value, em.float_value, em.bool_value "
                "FROM embedding_metadata em "
                "JOIN embeddings e ON e.id = em.id "
                "JOIN segments s ON s.id = e.segment_id "
                "JOIN collections c ON c.id = s.collection "
                "WHERE c.name = ? ORDER BY em.id",
                (collection_name,),
            ).fetchall()
        grouped: dict[str, dict[str, Any]] = {}
        documents: dict[str, str] = {}
        for embedding_id, key, string_value, int_value, float_value, bool_value in rows:
            metadata = grouped.setdefault(str(embedding_id), {})
            if key == "chroma:document":
                documents[str(embedding_id)] = str(string_value or "")
                continue
            if str(key).startswith("chroma:"):
                continue
            if string_value is not None:
                metadata[key] = string_value
            elif float_value is not None:
                metadata[key] = float_value
            elif int_value is not None:
                metadata[key] = int_value
            elif bool_value is not None:
                metadata[key] = bool(bool_value)
        return [
            StoredEntry(entry_id, documents.get(entry_id, ""), metadata)
            for entry_id, metadata in grouped.items()
        ]

    def rules(self) -> list[dict[str, Any]]:
        return [
            {"rule_id": entry.entry_id, "text": entry.document, "metadata": dict(entry.metadata)}
            for entry in self.entries("semantic_rules")
        ]

    def _connect_ro(self) -> sqlite3.Connection:
        connection = sqlite3.connect(f"{self.database.resolve().as_uri()}?mode=ro", uri=True, timeout=5)
        connection.execute("PRAGMA query_only = ON")
        return connection


class RuleIdentity:
    def __init__(self) -> None:
        self.exit_profiles = ExitProfileResolver(ExitExecutionContext())

    def of(self, metadata: dict[str, Any]) -> str:
        rule_type = str(metadata.get("rule_type") or "best_practice")
        if rule_type == "ai_mistake":
            mistake_type = str(metadata.get("mistake_type") or "").upper()
            if not mistake_type:
                source_pattern = str(metadata.get("source_pattern") or "").split("|")
                mistake_type = source_pattern[0].strip().upper() if source_pattern else ""
            confidence = str(metadata.get("entry_confidence") or metadata.get("confidence") or "").upper()
            return f"{rule_type}|{mistake_type}|{confidence}"
        declared = VectorMemoryRulesMixin.declared_conditions(metadata)
        direction = str(metadata.get("direction") or declared.get("direction") or "").upper()
        regime = str(metadata.get("regime") or declared.get("regime") or "").upper()
        if rule_type in ("anti_pattern", "corrective"):
            return f"loss_rules|{direction}|{regime}"
        if rule_type == "stop_policy":
            volatility = str(
                metadata.get("volatility_level") or metadata.get("volatility") or ""
            ).upper()
            adx_bucket = str(metadata.get("adx_bucket") or declared.get("adx_bucket") or "").upper()
            return (
                f"stop_policy|{direction}|{regime}|{volatility}|{adx_bucket}|"
                f"{metadata.get('source_timeframe_minutes')}"
            )
        if rule_type != "best_practice":
            return f"{rule_type}|{direction}|{regime}"
        adx_bucket = str(metadata.get("adx_bucket") or declared.get("adx_bucket") or "").upper()
        exit_profile = str(metadata.get("exit_profile_key") or "")
        if not exit_profile:
            exit_context = self.exit_profiles.resolve_rule_exit_execution_context(metadata)
            exit_profile = self.exit_profiles.format_exit_profile_from_context(exit_context)
        return f"{rule_type}|{direction}|{regime}|{adx_bucket}|{exit_profile}"

    def duplicate_groups(self, rules: list[dict[str, Any]]) -> list[tuple[str, list[dict[str, Any]]]]:
        groups: dict[str, list[dict[str, Any]]] = {}
        for rule in rules:
            groups.setdefault(self.of(rule["metadata"]), []).append(rule)
        return sorted(
            ((identity, entries) for identity, entries in groups.items() if len(entries) > 1),
            key=lambda item: item[0],
        )


class IsolatedBrainCopy:
    def __init__(self, source: ReadOnlyBrainStore, target: Path) -> None:
        self.source = source
        self.target = Path(target)

    def validate_target(self) -> None:
        source = self.source.brain_dir.resolve()
        target = self.target.resolve()
        if target == source or source in target.parents or target in source.parents:
            raise ValueError(f"copy target {target} overlaps source {source}")
        if target.exists() and any(target.iterdir()):
            raise ValueError(f"copy target {target} is not empty")

    def build(self) -> Any:
        self.validate_target()
        self.target.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(
            path=str(self.target),
            settings=Settings(anonymized_telemetry=False),
        )
        for collection_name in AVAILABLE_COLLECTIONS:
            entries = self.source.entries(collection_name)
            if not entries:
                continue
            collection = client.get_or_create_collection(
                name=collection_name, metadata={"hnsw:space": "cosine"},
            )
            collection.add(
                ids=[entry.entry_id for entry in entries],
                documents=[entry.document for entry in entries],
                metadatas=[dict(entry.metadata) for entry in entries],
                embeddings=[list(PLACEHOLDER_VECTOR) for _ in entries],
            )
        return client


class RuleRecomputer:
    def __init__(self, logger: Logger) -> None:
        self.logger = logger

    def recompute(self, client: Any, timeframe_minutes: int) -> None:
        service = VectorMemoryService(self.logger, client, timeframe_minutes=timeframe_minutes)
        exit_profiles = ExitProfileResolver(ExitExecutionContext())
        analyzer = TradePatternAnalyzer(exit_profiles)
        engine = BrainReflectionEngine(self.logger, service, analyzer, exit_profiles)
        engine.trigger_reflection()
        engine.trigger_loss_reflection()
        engine.trigger_ai_mistake_reflection()
        engine.trigger_stop_reflection()
        engine.retire_contradicted_rules()

    def rules(self, client: Any) -> list[dict[str, Any]]:
        collection = client.get_or_create_collection("semantic_rules")
        stored = collection.get(include=["documents", "metadatas"])
        rules: list[dict[str, Any]] = []
        for index, rule_id in enumerate(stored.get("ids") or []):
            documents = stored.get("documents") or []
            metadatas = stored.get("metadatas") or []
            rules.append({
                "rule_id": str(rule_id),
                "text": documents[index] if index < len(documents) else "",
                "metadata": dict(metadatas[index]) if index < len(metadatas) and metadatas[index] else {},
            })
        return rules


class RuleDiff:
    @staticmethod
    def compare(before: list[dict[str, Any]], after: list[dict[str, Any]]) -> dict[str, Any]:
        before_by_id = {rule["rule_id"]: rule for rule in before}
        after_by_id = {rule["rule_id"]: rule for rule in after}
        added = sorted(rule_id for rule_id in after_by_id if rule_id not in before_by_id)
        removed = sorted(rule_id for rule_id in before_by_id if rule_id not in after_by_id)
        changes: list[RuleChange] = []
        for rule_id in sorted(set(before_by_id) & set(after_by_id)):
            old_rule = before_by_id[rule_id]
            new_rule = after_by_id[rule_id]
            fields: dict[str, tuple[Any, Any]] = {}
            for field in DELTA_RULE_FIELDS:
                old_value = old_rule["metadata"].get(field)
                new_value = new_rule["metadata"].get(field)
                if old_value != new_value:
                    fields[field] = (old_value, new_value)
            if old_rule["text"] != new_rule["text"]:
                fields["text"] = (old_rule["text"], new_rule["text"])
            if fields:
                changes.append(RuleChange(rule_id=rule_id, changed_fields=fields))
        return {"added": added, "removed": removed, "changed": changes}


class AuditReport:
    def __init__(self, identity: RuleIdentity) -> None:
        self.identity = identity

    @staticmethod
    def _short(value: Any, limit: int = 90) -> str:
        text = repr(value)
        return text if len(text) <= limit else text[: limit - 3] + "..."

    def duplicates(self, label: str, rules: list[dict[str, Any]]) -> list[str]:
        groups = self.identity.duplicate_groups(rules)
        active = sum(1 for rule in rules if rule["metadata"].get("active", True))
        lines = [f"{label}: rules={len(rules)} active={active} duplicate groups={len(groups)}"]
        for identity, entries in groups:
            lines.append(f"  duplicate {identity}")
            for rule in entries:
                state = "ACTIVE" if rule["metadata"].get("active", True) else "inactive"
                lines.append(f"    {rule['rule_id']} [{state}]")
        return [line.rstrip() for line in lines]

    def change_lines(self, diff: dict[str, Any]) -> list[str]:
        lines = [f"added rules ({len(diff['added'])}): {', '.join(diff['added']) or '-'}"]
        lines.append(f"removed rules ({len(diff['removed'])}): {', '.join(diff['removed']) or '-'}")
        lines.append(f"changed rules ({len(diff['changed'])}):")
        for change in diff["changed"]:
            lines.append(f"  {change.rule_id}")
            for field, (old_value, new_value) in change.changed_fields.items():
                lines.append(
                    f"    {field}: {self._short(old_value)} -> {self._short(new_value)}"
                )
        return lines

    def render(
        self,
        source: ReadOnlyBrainStore,
        before_rules: list[dict[str, Any]],
        source_unchanged: bool,
        diff: dict[str, Any],
        after_rules: list[dict[str, Any]],
        target: Path,
    ) -> str:
        lines = [
            f"source: {source.brain_dir}",
            *self.duplicates("source audit", before_rules),
            f"recalculation copy: {target}",
            *self.change_lines(diff),
            *self.duplicates("recalculated", after_rules),
            f"source fingerprint unchanged: {'yes' if source_unchanged else 'no'}",
        ]
        return "\n".join(lines)


def _resolve_brain_dir(args: argparse.Namespace) -> tuple[Path, int]:
    if args.brain_dir is not None and args.timeframe is not None:
        timeframe = TimeframeValidator.validate_and_normalize(args.timeframe)
        brain_dir = Path(args.brain_dir)
    else:
        location = MarketPaths.locate(args.market)
        timeframe = TimeframeValidator.validate_and_normalize(args.timeframe or location.timeframe)
        brain_dir = Path(args.brain_dir) if args.brain_dir else Path(location.trading_dir) / (
            f"brain_{location.pair.replace('/', '_')}_{timeframe}"
        )
    return brain_dir, TimeframeValidator.to_minutes(timeframe)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(
        description="Audit duplicate semantic rules and recompute them on an isolated copy of the experiences"
    )
    parser.add_argument("--market", default=None, help="market id prefix or label; default: the only active market")
    parser.add_argument("--brain-dir", type=Path, default=None)
    parser.add_argument("--timeframe", default=None)
    parser.add_argument("--work-dir", type=Path, default=None,
                        help="keep the isolated copy at this empty directory instead of a temporary one")
    args = parser.parse_args(argv)
    try:
        brain_dir, timeframe_minutes = _resolve_brain_dir(args)
    except LookupError as error:
        MarketPaths.report_lookup_error(error)
        return 2
    if not brain_dir.is_dir() or not (brain_dir / "chroma.sqlite3").is_file():
        print(f"Error: no brain store at {brain_dir}", file=sys.stderr)
        return 1
    source = ReadOnlyBrainStore(brain_dir)
    before_rules = source.rules()
    fingerprint_before = source.fingerprint()
    temporary: tempfile.TemporaryDirectory[str] | None = None
    if args.work_dir is not None:
        target = args.work_dir
    else:
        temporary = tempfile.TemporaryDirectory(prefix="brain_rule_audit_")
        target = Path(temporary.name)
    logger = cast(Logger, logging.getLogger("brain_rule_audit"))
    try:
        copy = IsolatedBrainCopy(source, target)
        try:
            client = copy.build()
        except ValueError as error:
            print(f"Error: {error}", file=sys.stderr)
            return 2
        recomputer = RuleRecomputer(logger)
        recomputer.recompute(client, timeframe_minutes)
        after_rules = recomputer.rules(client)
        source_unchanged = fingerprint_before == source.fingerprint()
        report = AuditReport(RuleIdentity())
        print(report.render(
            source, before_rules, source_unchanged, RuleDiff.compare(before_rules, after_rules), after_rules, target,
        ))
        return 0
    finally:
        if temporary is not None:
            temporary.cleanup()


if __name__ == "__main__":
    sys.exit(main())
