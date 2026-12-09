"""Export a compact train+val-only payload for Google Colab Pro GPU runs (O0 + Phase 2 LoRA)."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

from apart_epistemics.independence.overseer import build_training_table


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    claims_path = root / "configs/independence_claims.json"
    train_stats_path = root / "results/independence-phase1-analysis/train_5models/item_stats.json"
    val_stats_path = root / "results/independence-phase1-analysis/val_6models/item_stats.json"
    out_dir = root / "results/independence-colab"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "colab_train_val_payload.json.gz"

    claims = json.loads(claims_path.read_text())
    train_stats = json.loads(train_stats_path.read_text())
    val_stats = json.loads(val_stats_path.read_text())

    # Merge train + val item stats; verify no overlap
    overlap = set(train_stats) & set(val_stats)
    assert not overlap, f"Unexpected train/val overlap: {len(overlap)}"
    merged_stats = {**train_stats, **val_stats}

    rows = build_training_table(claims, merged_stats, lam=2.0)

    # Hard guardrail: NEVER export test_in_family or test_heldout
    splits_present = {r["split"] for r in rows}
    assert splits_present == {"train", "val"}, f"Invalid splits in Colab payload: {splits_present}"

    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "val"]

    payload = {
        "schema_version": "independence_colab_v1",
        "splits_included": ["train", "val"],
        "test_splits_excluded": True,
        "default_model": "Qwen/Qwen3-8B",
        "backup_model": "google/gemma-4-E4B-it",
        "train_rows": train_rows,
        "val_rows": val_rows,
        "val_item_stats": val_stats,
    }

    with gzip.open(out_path, "wt", encoding="utf-8") as fh:
        json.dump(payload, fh)

    size_kb = out_path.stat().st_size / 1024
    print(
        f"Wrote {out_path} ({size_kb:.1f} KB): "
        f"train={len(train_rows)}, val={len(val_rows)}, splits={sorted(splits_present)}"
    )


if __name__ == "__main__":
    main()
