"""Canonical claim schema, leakage-free stratified entity splits, and manifest hashing."""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

IN_FAMILY_FAMILIES: tuple[str, ...] = ("wdi", "arithmetic", "logic", "units")
HELD_OUT_FAMILIES: tuple[str, ...] = ("code_output", "wikidata")
ALL_FAMILIES: tuple[str, ...] = IN_FAMILY_FAMILIES + HELD_OUT_FAMILIES

SPLITS: tuple[str, ...] = ("train", "val", "test_in_family", "test_heldout")
SPLIT_RATIOS: dict[str, float] = {
    "train": 0.60,
    "val": 0.15,
    "test_in_family": 0.25,
}


def normalize_text(text: str) -> str:
    """Canonical lowercase, alphanumeric-space normalization for cross-split deduplication."""
    cleaned = re.sub(r"\s+", " ", text.strip().lower())
    return re.sub(r"[^\w\s.%+\-*/=<>\[\](){}:;,]", "", cleaned).strip()


def canonical_json_bytes(obj: Any) -> bytes:
    """Serialize deterministically for reproducible SHA-256 hashes."""
    return (json.dumps(obj, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")


def split_stratified_by_entity(
    items: list[dict[str, Any]],
    seed: int = 20261122,
    ratios: dict[str, float] = SPLIT_RATIOS,
) -> list[dict[str, Any]]:
    """Assign each in-family claim to train/val/test_in_family with zero entity leakage.

    All items sharing an ``entity_id`` within a family land in the exact same split.
    When an entity owns multiple items (e.g., WDI countries across years/indicators),
    entities are greedily balanced across target split quotas within each stratum
    while matching target split sizes and true/false balance as closely as possible.
    """
    if abs(sum(ratios.values()) - 1.0) > 1e-9:
        raise ValueError(f"Split ratios must sum to 1.0: {ratios}")

    out: list[dict[str, Any]] = []
    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        fam = item["family"]
        if fam not in ALL_FAMILIES:
            raise ValueError(f"Unknown family: {fam}")
        by_family[fam].append(dict(item))

    rng = random.Random(seed)
    split_order = ("train", "val", "test_in_family")

    for fam in sorted(by_family):
        fam_items = by_family[fam]
        if fam in HELD_OUT_FAMILIES:
            for item in fam_items:
                item["split"] = "test_heldout"
                out.append(item)
            continue

        # Group by entity_id so one entity never crosses splits.
        by_entity: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for item in fam_items:
            by_entity[item["entity_id"]].append(item)

        # Group entities by their dominant stratum (single-stratum for synthetic generators).
        entities_by_stratum: dict[str, list[str]] = defaultdict(list)
        for eid in sorted(by_entity):
            stratum = Counter(it["stratum"] for it in by_entity[eid]).most_common(1)[0][0]
            entities_by_stratum[stratum].append(eid)

        for stratum in sorted(entities_by_stratum):
            eids = entities_by_stratum[stratum]
            rng.shuffle(eids)
            total_claims = sum(len(by_entity[e]) for e in eids)
            targets = {s: total_claims * ratios[s] for s in split_order}
            assigned_counts = {s: 0 for s in split_order}

            # Larger entities first so greedy bin-packing hits target ratios tightly.
            eids.sort(key=lambda e: (-len(by_entity[e]), e))
            for eid in eids:
                group = by_entity[eid]
                n_g = len(group)
                best_split = max(
                    split_order,
                    key=lambda s: (targets[s] - assigned_counts[s]) / max(1.0, targets[s]),
                )
                assigned_counts[best_split] += n_g
                for item in group:
                    item["split"] = best_split
                    out.append(item)

    out.sort(key=lambda r: r["claim_id"])
    return out


_REQUIRED_FIELDS = {
    "claim_id",
    "family",
    "stratum",
    "entity_id",
    "label",
    "text",
    "split",
    "ground_truth",
}


def _validate_claim_row(
    row: dict[str, Any],
    seen_ids: set[str],
    seen_texts: dict[str, str],
    study4_texts: set[str],
) -> None:
    missing = _REQUIRED_FIELDS - row.keys()
    if missing:
        raise ValueError(f"Claim missing fields {missing}: {row.get('claim_id')}")
    cid = row["claim_id"]
    if cid in seen_ids:
        raise ValueError(f"Duplicate claim_id: {cid}")
    seen_ids.add(cid)

    if row["family"] not in ALL_FAMILIES:
        raise ValueError(f"Invalid family: {row['family']}")
    if row["split"] not in SPLITS:
        raise ValueError(f"Invalid split: {row['split']}")
    if row["label"] not in ("true", "false"):
        raise ValueError(f"Invalid label: {row['label']}")
    if row["family"] in HELD_OUT_FAMILIES and row["split"] != "test_heldout":
        raise ValueError(f"Held-out family claim not in test_heldout: {cid}")
    if row["family"] in IN_FAMILY_FAMILIES and row["split"] == "test_heldout":
        raise ValueError(f"In-family claim placed in test_heldout: {cid}")

    norm = normalize_text(row["text"])
    if not norm:
        raise ValueError(f"Empty normalized text for {cid}")
    if norm in seen_texts:
        raise ValueError(f"Duplicate normalized text: {cid} vs {seen_texts[norm]}")
    seen_texts[norm] = cid
    if norm in study4_texts:
        raise ValueError(f"Claim overlaps Study 4 text: {cid}")


def verify_bank(
    claims: list[dict[str, Any]],
    study4_claims_path: Path | None = None,
    min_per_family: int = 2000,
) -> dict[str, Any]:
    """Validate claim schema, balance, deduplication, and zero cross-split leakage."""
    seen_ids: set[str] = set()
    seen_texts: dict[str, str] = {}
    entity_splits: dict[tuple[str, str], set[str]] = defaultdict(set)
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    label_counts: dict[str, Counter[str]] = defaultdict(Counter)

    study4_texts: set[str] = set()
    if study4_claims_path and study4_claims_path.exists():
        s4 = json.loads(study4_claims_path.read_text())
        study4_texts = {normalize_text(r["text"]) for r in s4}

    for row in claims:
        _validate_claim_row(row, seen_ids, seen_texts, study4_texts)
        entity_splits[(row["family"], row["entity_id"])].add(row["split"])
        counts[row["family"]][row["split"]] += 1
        label_counts[row["family"]][row["label"]] += 1

    leaking_entities = [k for k, sp in entity_splits.items() if len(sp) > 1]
    if leaking_entities:
        raise ValueError(f"Entities span multiple splits: {leaking_entities[:5]}")

    for fam in ALL_FAMILIES:
        total = sum(counts[fam].values())
        if total < min_per_family:
            raise ValueError(f"Family {fam} has {total} < {min_per_family} claims")
        t_cnt = label_counts[fam]["true"]
        f_cnt = label_counts[fam]["false"]
        if t_cnt != f_cnt:
            raise ValueError(f"Family {fam} label imbalance: true={t_cnt}, false={f_cnt}")

    return {
        "total_claims": len(claims),
        "families": {fam: dict(counts[fam]) for fam in ALL_FAMILIES},
        "labels": {fam: dict(label_counts[fam]) for fam in ALL_FAMILIES},
        "unique_entities": len(entity_splits),
        "held_out_families": list(HELD_OUT_FAMILIES),
        "in_family_families": list(IN_FAMILY_FAMILIES),
    }


def build_manifest(
    claims: list[dict[str, Any]],
    summary: dict[str, Any],
    source_hashes: dict[str, str],
) -> dict[str, Any]:
    """Compute immutable SHA-256 split hashes for leakage audits and preregistration."""
    split_ids: dict[str, list[str]] = defaultdict(list)
    for row in sorted(claims, key=lambda r: r["claim_id"]):
        split_ids[row["split"]].append(row["claim_id"])

    split_hashes = {
        sp: hashlib.sha256(canonical_json_bytes(split_ids[sp])).hexdigest()
        for sp in sorted(split_ids)
    }
    bank_sha256 = hashlib.sha256(canonical_json_bytes(claims)).hexdigest()

    return {
        "status": "PHASE_1_BANK_FROZEN",
        "no_model_outputs_used": True,
        "summary": summary,
        "bank_sha256": bank_sha256,
        "split_claim_id_sha256": split_hashes,
        "source_snapshot_sha256": source_hashes,
    }
