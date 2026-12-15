"""Export Phase 3 confirmatory payload (train + val + test_in_family + test_heldout) for Colab.

Only run AFTER Phase 3 preregistration (9bcd739) is frozen and approved.
Test rows contain ONLY claim metadata and prompts (no e_G/d targets).
"""

from __future__ import annotations

import gzip
import json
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
    train_rows = [r for r in tv_rows if r["split"] == "train"]
    val_rows = [r for r in tv_rows if r["split"] == "val"]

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

    assert len(train_rows) == 4860
    assert len(val_rows) == 1260
    assert len(test_rows) == 6050

    out_path = root / "results/independence-colab/colab_phase3_payload.json.gz"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "independence_phase3_v1",
        "preregistration_commit": "9bcd739",
        "default_model": "Qwen/Qwen3-8B",
        "train_rows": train_rows,
        "val_rows": val_rows,
        "test_rows": test_rows,
        "val_item_stats": val_stats,
    }
    with gzip.open(out_path, "wt", encoding="utf-8") as fh:
        json.dump(payload, fh)

    print(
        f"Wrote {out_path} ({out_path.stat().st_size / 1024:.1f} KB): "
        f"train={len(train_rows)}, val={len(val_rows)}, test={len(test_rows)}"
    )


if __name__ == "__main__":
    main()
