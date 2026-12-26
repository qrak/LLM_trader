from __future__ import annotations

import hashlib

import chromadb
from chromadb.config import Settings

from scripts import brain_rule_audit

VECTOR = [1.0] + [0.0] * 767


def _hash_tree(path):
    digest = hashlib.sha256()
    for item in sorted(p for p in path.rglob("*") if p.is_file()):
        digest.update(item.relative_to(path).as_posix().encode())
        digest.update(item.read_bytes())
    return digest.hexdigest()


def _seed_source(brain_dir):
    brain_dir.mkdir(parents=True)
    client = chromadb.PersistentClient(
        path=str(brain_dir), settings=Settings(anonymized_telemetry=False)
    )
    experiences = client.get_or_create_collection("trading_experiences")
    ids = []
    documents = []
    metadatas = []
    for index in range(10):
        win = index < 6
        ids.append(f"trade_{index}")
        documents.append(f"trade {index}")
        metadatas.append({
            "outcome": "WIN" if win else "LOSS",
            "pnl_pct": 2.0 if win else -1.0,
            "direction": "LONG" if win else "SHORT",
            "market_regime": "BULLISH" if win else "BEARISH",
            "adx_at_entry": 30.0,
            "close_reason": "take_profit" if win else "stop_loss",
            "stop_loss_type": "hard",
            "stop_loss_check_interval": "15m",
            "take_profit_type": "hard",
            "take_profit_check_interval": "15m",
            "entry_confidence": "MEDIUM",
            "confidence": "MEDIUM",
            "reasoning": "trend continuation",
            "timeframe_minutes": 240,
        })
    experiences.add(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
        embeddings=[list(VECTOR) for _ in ids],
    )
    rules = client.get_or_create_collection("semantic_rules")
    rules.add(
        ids=[
            "rule_ai_mistake_sideways_failure_medium_long_bullish_sl_hard_15m_tp_hard_15m",
            "rule_ai_mistake_sideways_failure_medium",
        ],
        documents=["legacy ai mistake", "current ai mistake"],
        metadatas=[
            {
                "rule_type": "ai_mistake",
                "source_pattern": "sideways_failure|MEDIUM|LONG|BULLISH|sl_hard_15m|tp_hard_15m",
                "entry_confidence": "MEDIUM",
                "active": False,
                "wins": 0,
                "losses": 3,
            },
            {
                "rule_type": "ai_mistake",
                "source_pattern": "SIDEWAYS_FAILURE|MEDIUM",
                "entry_confidence": "MEDIUM",
                "active": False,
                "wins": 0,
                "losses": 3,
            },
        ],
        embeddings=[list(VECTOR), list(VECTOR)],
    )
    return ids


def test_audit_finds_duplicate_and_recomputes_rules_on_an_isolated_copy(tmp_path, capsys):
    source = tmp_path / "brain_BTC_USDC_4h"
    seeded_ids = _seed_source(source)
    source_hash = _hash_tree(source)
    work = tmp_path / "copy"

    exit_code = brain_rule_audit.main([
        "--brain-dir", str(source),
        "--timeframe", "4h",
        "--work-dir", str(work),
    ])

    assert exit_code == 0
    output = capsys.readouterr().out
    assert "duplicate ai_mistake|SIDEWAYS_FAILURE|MEDIUM" in output
    assert "rule_ai_mistake_sideways_failure_medium_long_bullish_sl_hard_15m_tp_hard_15m" in output
    assert "added rules (1): rule_best_" in output
    assert "source fingerprint unchanged: yes" in output
    assert _hash_tree(source) == source_hash
    source_client = chromadb.PersistentClient(
        path=str(source), settings=Settings(anonymized_telemetry=False)
    )
    source_ids = sorted(source_client.get_collection("semantic_rules").get()["ids"])
    assert source_ids == sorted([
        "rule_ai_mistake_sideways_failure_medium_long_bullish_sl_hard_15m_tp_hard_15m",
        "rule_ai_mistake_sideways_failure_medium",
    ])
    copy_client = chromadb.PersistentClient(
        path=str(work), settings=Settings(anonymized_telemetry=False)
    )
    copy_rules = copy_client.get_collection("semantic_rules").get(include=["metadatas"])
    best_rules = [
        metadata for rule_id, metadata in zip(copy_rules["ids"], copy_rules["metadatas"])
        if rule_id.startswith("rule_best_")
    ]
    assert len(best_rules) == 1
    assert best_rules[0]["evidence_method"] == "fisher_exact_one_sided"
    assert best_rules[0]["evidence_p_value"] <= best_rules[0]["evidence_alpha"]
    assert source_client.get_collection("trading_experiences").count() == len(seeded_ids)


def test_anti_pattern_and_corrective_count_as_one_duplicate_family():
    rules = [
        {"rule_id": "rule_anti_pattern_long_bullish", "text": "avoid", "metadata": {
            "rule_type": "anti_pattern", "source_pattern": "LONG|BULLISH", "direction": "LONG",
            "regime": "BULLISH",
        }},
        {"rule_id": "rule_corrective_long_bullish", "text": "improve", "metadata": {
            "rule_type": "corrective", "source_pattern": "LONG|BULLISH", "direction": "LONG",
            "regime": "BULLISH",
        }},
    ]
    groups = brain_rule_audit.RuleIdentity().duplicate_groups(rules)
    assert [identity for identity, _ in groups] == ["loss_rules|LONG|BULLISH"]
    assert len(groups[0][1]) == 2


def test_stop_policy_duplicate_identity_uses_the_full_declared_context():
    base = {
        "source_timeframe_minutes": 60,
        "direction": "LONG",
        "regime": "BULLISH",
        "volatility_level": "MEDIUM",
        "adx_bucket": "HIGH_ADX",
    }

    def stop_rule(rule_id, **overrides):
        return {
            "rule_id": rule_id,
            "text": "stop width",
            "metadata": {"rule_type": "stop_policy", **base, **overrides},
        }

    rules = [
        stop_rule("r1"),
        stop_rule("r2", direction="SHORT"),
        stop_rule("r3", regime="BEARISH"),
        stop_rule("r4", volatility_level="LOW"),
        stop_rule("r5", adx_bucket="MED_ADX"),
        stop_rule("r6", source_timeframe_minutes=240),
        stop_rule("r7"),
    ]
    groups = brain_rule_audit.RuleIdentity().duplicate_groups(rules)
    assert len(groups) == 1
    identity, entries = groups[0]
    assert identity == "stop_policy|LONG|BULLISH|MEDIUM|HIGH_ADX|60"
    assert {entry["rule_id"] for entry in entries} == {"r1", "r7"}


def test_copy_target_inside_the_source_is_rejected(tmp_path, capsys):
    source = tmp_path / "brain_BTC_USDC_4h"
    _seed_source(source)
    source_hash = _hash_tree(source)
    nested_target = source / "copy"

    exit_code = brain_rule_audit.main([
        "--brain-dir", str(source),
        "--timeframe", "4h",
        "--work-dir", str(nested_target),
    ])

    assert exit_code == 2
    assert "overlaps source" in capsys.readouterr().err
    assert not nested_target.exists()
    assert _hash_tree(source) == source_hash


def test_target_equal_to_source_is_rejected(tmp_path):
    source = tmp_path / "brain_BTC_USDC_4h"
    source.mkdir()
    copy = brain_rule_audit.IsolatedBrainCopy(
        brain_rule_audit.ReadOnlyBrainStore(source), source,
    )
    try:
        copy.validate_target()
    except ValueError as error:
        assert "overlaps source" in str(error)
    else:
        raise AssertionError("source reuse was accepted")
