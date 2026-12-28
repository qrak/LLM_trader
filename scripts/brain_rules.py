

from __future__ import annotations

import argparse
import hashlib
import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import chromadb

from scripts.market_paths import MarketPaths
from src.trading.vector_memory import (
    VectorMemoryService,
    brain_store_path,
)
from src.utils.timeframe_validator import TimeframeValidator

RULES_COLLECTION = "semantic_rules"


def _fingerprint(path: Path) -> str:

    database = path / "chroma.sqlite3"
    if not database.is_file():
        return "missing"
    digest = hashlib.sha256(database.read_bytes()).hexdigest()
    return f"{digest[:16]} ({database.stat().st_size} B)"


class BrainRuleStore:
    def __init__(
        self,
        brain_dir: Path,
        timeframe_minutes: int,
        logger: logging.Logger | None = None,
    ) -> None:
        self.brain_dir = brain_dir
        self.logger = logger or logging.getLogger("brain_rules")
        self.client = chromadb.PersistentClient(path=str(brain_dir))
        self.collection = self.client.get_collection(RULES_COLLECTION)
        self.service = VectorMemoryService(
            self.logger,
            self.client,
            timeframe_minutes=timeframe_minutes,
        )

    def rules(self) -> list[dict]:

        stored = self.collection.get(include=["documents", "metadatas"])
        entries: list[dict] = []
        for index, rule_id in enumerate(stored["ids"]):
            entries.append({
                "rule_id": rule_id,
                "text": stored["documents"][index] if stored["documents"] else "",
                "metadata": stored["metadatas"][index] if stored["metadatas"] else {},
            })
        return entries

    def prompt_block(self) -> str:

        return self.service.get_anti_patterns_for_prompt(k=2)

    def deactivate(self, rule_ids: list[str], reason: str, dry_run: bool = False) -> bool:

        if dry_run:
            for rule_id in rule_ids:
                print(f"would deactivate {rule_id} ({reason or 'no reason given'})")
            return True
        results = [self.service.deactivate_semantic_rule(rule_id, reason) for rule_id in rule_ids]
        return all(results)

    def reactivate(self, rule_ids: list[str], dry_run: bool = False) -> bool:

        stored = self.collection.get(include=["documents", "metadatas"])
        documents = stored["documents"] or []
        metadatas = stored["metadatas"] or []
        entries = {
            rule_id: (documents[index], metadatas[index])
            for index, rule_id in enumerate(stored["ids"])
        }
        results = []
        for rule_id in rule_ids:
            entry = entries.get(rule_id)
            if entry is None:
                print(f"unknown rule: {rule_id}")
                results.append(False)
                continue
            if dry_run:
                print(f"would reactivate {rule_id}")
                results.append(True)
                continue
            text, metadata = entry
            restored = dict(metadata)
            restored.pop("deactivated_at", None)
            restored.pop("deactivation_reason", None)
            restored["active"] = True
            results.append(self.service.store_semantic_rule(rule_id, text, metadata=restored))
        return all(results)


def _print_rules(store: BrainRuleStore) -> None:
    entries = store.rules()
    active = [entry for entry in entries if entry["metadata"].get("active", True)]
    print(f"\n=== {store.brain_dir} ===")
    print(f"rules: {len(entries)} total, {len(active)} active, fingerprint {_fingerprint(store.brain_dir)}\n")
    if not entries:
        print("(no rules stored)")
        return
    for entry in entries:
        metadata = entry["metadata"]
        state = "ACTIVE" if metadata.get("active", True) else "inactive"
        declared = store.service.declared_conditions(metadata)
        scope = " / ".join(
            declared.get(key, "") for key in ("direction", "regime", "adx_bucket") if declared.get(key)
        ) or "global"
        print(f"{entry['rule_id']}")
        print(
            f"  {state} · {metadata.get('rule_type', '?')} · "
            f"scope=[{scope}] · "
            f"source_pattern={metadata.get('source_pattern', '?')} · "
            f"support_count={metadata.get('support_count', '?')}"
        )
        print(f"  {entry['text']}")
        if metadata.get("deactivation_reason"):
            print(f"  retired because: {metadata['deactivation_reason']}")
        print()


def _print_prompt_block(store: BrainRuleStore) -> None:
    block = store.prompt_block()
    print(f"\n=== prompt block for {store.brain_dir} ===\n")
    if block:
        print(block)
    else:
        print("(empty — no AVOID / IMPROVE / AI-MISTAKE section will be injected)")
    print(f"\nfingerprint {_fingerprint(store.brain_dir)}")


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if callable(reconfigure):
        reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description="List, inspect and retire the semantic rules of a trading brain.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "A rule is never deleted: deactivate sets active=false and every read path filters on active; "
            "reactivate re-stores the same text with active=true."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    for name, help_text in (
        ("list", "show every stored rule and whether it is active"),
        ("check", "print the anti-pattern block this service renders"),
    ):
        command = sub.add_parser(name, help=help_text)
        command.add_argument("--market", default=None)
        command.add_argument("--brain-dir", type=Path, default=None)
        command.add_argument("--timeframe", default=None)

    retire = sub.add_parser("deactivate", help="retire one or more rules by id")
    retire.add_argument("--market", default=None)
    retire.add_argument("--id", dest="ids", action="append", required=True)
    retire.add_argument("--reason", default="")
    retire.add_argument("--dry-run", action="store_true")
    retire.add_argument("--brain-dir", type=Path, default=None)
    retire.add_argument("--timeframe", default=None)

    restore = sub.add_parser("reactivate", help="make a retired rule active again by id")
    restore.add_argument("--market", default=None)
    restore.add_argument("--id", dest="ids", action="append", required=True)
    restore.add_argument("--dry-run", action="store_true")
    restore.add_argument("--brain-dir", type=Path, default=None)
    restore.add_argument("--timeframe", default=None)

    args = parser.parse_args(argv)

    if args.brain_dir is not None and args.timeframe is not None:
        timeframe = TimeframeValidator.validate_and_normalize(args.timeframe)
        brain_dir = args.brain_dir
    else:
        try:
            location = MarketPaths.locate(args.market)
        except LookupError as error:
            MarketPaths.report_lookup_error(error)
            return 2
        timeframe = TimeframeValidator.validate_and_normalize(args.timeframe or location.timeframe)
        brain_dir = args.brain_dir or Path(
            brain_store_path(location.market_dir, location.pair, timeframe)
        )
    timeframe_minutes = TimeframeValidator.to_minutes(timeframe)

    if not brain_dir.is_dir():
        print(f"Error: no brain directory at {brain_dir} (timeframe={timeframe})")
        return 1

    store = BrainRuleStore(brain_dir, timeframe_minutes)

    if args.command == "list":
        _print_rules(store)
        return 0

    if args.command == "check":
        _print_prompt_block(store)
        return 0

    if args.command == "reactivate":
        ok = store.reactivate(args.ids, dry_run=args.dry_run)
    else:
        ok = store.deactivate(args.ids, args.reason, dry_run=args.dry_run)
    if not args.dry_run:
        _print_rules(store)
        _print_prompt_block(store)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
