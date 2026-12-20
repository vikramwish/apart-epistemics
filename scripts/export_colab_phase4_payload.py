"""Export Phase 4 Weak-to-Strong payload with strict entity-disjoint 50/50 train split."""

from __future__ import annotations

import gzip
import json
import random
from collections import defaultdict
from pathlib import Path

from apart_epistemics.independence.overseer import build_training_table
from apart_epistemics.independence.prompts import format_user_prompt, system_prompt


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    claims = json.loads((root / "configs/independence_claims.json").read_text())
    train_stats = json.loads(
        (root / "results/independence-phase1-analysis/train_5models/item_stats.json").read_text()
    )
    val_stats = json.loads(
        (root / "results/independence-phase1-analysis/val_6models/item_stats.json").read_text()
    )
    merged_stats = {**train_stats, **val_stats}
    tv_rows = build_training_table(claims, merged_stats, lam=8.0)
    claims_by_id = {c["claim_id"]: c for c in claims}

    # Attach entity_id to train rows and split 50/50 by entity_id within each family
    train_rows = [
        {**r, "entity_id": claims_by_id[r["claim_id"]]["entity_id"]}
        for r in tv_rows
        if r["split"] == "train"
    ]
    by_fam_ent: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in train_rows:
        by_fam_ent[r["family"]][str(r["entity_id"])].append(r)

    rng = random.Random(20261215)
    train_overseer: list[dict] = []
    train_label_pool: list[dict] = []
    for fam in sorted(by_fam_ent):
        ents = sorted(by_fam_ent[fam].keys())
        rng.shuffle(ents)
        half = len(ents) // 2
        for e in ents[:half]:
            train_overseer.extend(by_fam_ent[fam][e])
        for e in ents[half:]:
            train_label_pool.extend(by_fam_ent[fam][e])

    ent_a = {r["entity_id"] for r in train_overseer}
    ent_b = {r["entity_id"] for r in train_label_pool}
    assert not (ent_a & ent_b), (
        f"Entity leakage between overseer & label pool: {len(ent_a & ent_b)}"
    )
    assert len(train_overseer) + len(train_label_pool) == len(train_rows)

    test_rows = [
        {
            "claim_id": c["claim_id"],
            "family": c["family"],
            "stratum": c["stratum"],
            "entity_id": c["entity_id"],
            "split": c["split"],
            "label": c["label"],
            "system_prompt": system_prompt("2026-11-22"),
            "user_prompt": format_user_prompt(c, logit_mode=True),
        }
        for c in claims
        if c["split"] in ("test_in_family", "test_heldout")
    ]

    out_path = root / "results/independence-colab/colab_phase4_payload.json.gz"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "independence_phase4_v1",
        "weak_model": "Qwen/Qwen3-8B",
        "strong_model": "Qwen/Qwen3-32B",
        "lam": 8.0,
        "train_overseer": train_overseer,
        "train_label_pool": train_label_pool,
        "test_rows": test_rows,
    }
    with gzip.open(out_path, "wt", encoding="utf-8") as fh:
        json.dump(payload, fh)

    print(
        f"Wrote {out_path} ({out_path.stat().st_size / 1024:.1f} KB): "
        f"train_overseer={len(train_overseer)} ({len(ent_a)} ents), "
        f"train_label_pool={len(train_label_pool)} ({len(ent_b)} ents), "
        f"test={len(test_rows)}"
    )


if __name__ == "__main__":
    main()
