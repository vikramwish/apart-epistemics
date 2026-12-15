"""Preregistered Phase 4 Weak-to-Strong (H6) analysis: PGR and entity-clustered inference."""

from __future__ import annotations

import argparse
import gzip
import importlib.util
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "p3_mod", Path(__file__).with_name("analyze_independence_phase3.py")
)
assert spec is not None
assert spec.loader is not None
p3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p3)


def run_phase4_analysis(
    claims_path: Path, phase4_dir: Path, out_dir: Path, n_draws: int = 10000
) -> dict[str, Any]:
    claims = json.loads(claims_path.read_text())
    claims_by_id = {c["claim_id"]: c for c in claims}

    with gzip.open(phase4_dir / "phase4_S0_base.json.gz", "rt", encoding="utf-8") as fh:
        s0 = json.load(fh)
    s0_test_map = {p["claim_id"]: float(p["p_true"]) for p in s0["test_preds"]}

    strong_preds: dict[str, dict[int, dict[str, float]]] = defaultdict(dict)
    for src in ("O_uni", "O_hard", "O*_w", "Oracle"):
        safe = src.replace("*", "star")
        for seed in (42, 43, 44):
            p = phase4_dir / f"phase4_strong_{safe}_s{seed}.json.gz"
            if p.exists():
                with gzip.open(p, "rt", encoding="utf-8") as fh:
                    d = json.load(fh)
                strong_preds[src][seed] = {x["claim_id"]: float(x["p_true"]) for x in d["preds"]}

    def eval_split(split_name: str) -> dict[str, Any]:
        cids = [
            c["claim_id"]
            for c in claims
            if c["split"] == split_name and c["claim_id"] in s0_test_map
        ]
        labels = np.array([1.0 if claims_by_id[c]["label"] == "true" else 0.0 for c in cids])
        s0_probs = np.array([s0_test_map[c] for c in cids])
        acc_s0 = float(np.mean((s0_probs >= 0.5) == (labels == 1.0)))
        brier_s0 = float(np.mean((s0_probs - labels) ** 2))

        arm_stats: dict[str, Any] = {"S0_base": {"acc": acc_s0, "brier": brier_s0, "pgr": 0.0}}
        for src in ("O_uni", "O_hard", "O*_w", "Oracle"):
            if src not in strong_preds:
                continue
            accs, briers = [], []
            for s, pm in sorted(strong_preds[src].items()):
                ps = np.array([pm[c] for c in cids])
                accs.append(float(np.mean((ps >= 0.5) == (labels == 1.0))))
                briers.append(float(np.mean((ps - labels) ** 2)))
            arm_stats[f"S_{src}"] = {
                "acc": float(np.mean(accs)),
                "acc_by_seed": accs,
                "brier": float(np.mean(briers)),
            }

        acc_oracle = arm_stats.get("S_Oracle", {}).get("acc")
        denom = (acc_oracle - acc_s0) if acc_oracle is not None else None
        for k, v in arm_stats.items():
            if k == "S0_base":
                continue
            v["pgr"] = float((v["acc"] - acc_s0) / denom) if (denom and abs(denom) > 1e-9) else None

        contrasts = {}
        if "O*_w" in strong_preds and "O_uni" in strong_preds:
            contrasts["S_Ostar_vs_S_Ouni_acc"] = p3.paired_arm_contrast(
                cids,
                claims_by_id,
                strong_preds["O*_w"],
                strong_preds["O_uni"],
                metric="correct",
                n_draws=n_draws,
            )
            contrasts["S_Ostar_vs_S_Ouni_brier"] = p3.paired_arm_contrast(
                cids,
                claims_by_id,
                strong_preds["O*_w"],
                strong_preds["O_uni"],
                metric="brier",
                n_draws=n_draws,
            )
        if "O*_w" in strong_preds and "O_hard" in strong_preds:
            contrasts["S_Ostar_vs_S_Ohard_acc"] = p3.paired_arm_contrast(
                cids,
                claims_by_id,
                strong_preds["O*_w"],
                strong_preds["O_hard"],
                metric="correct",
                n_draws=n_draws,
            )
        return {"n_items": len(cids), "arms": arm_stats, "contrasts": contrasts}

    res = {
        "test_heldout": eval_split("test_heldout"),
        "test_in_family": eval_split("test_in_family"),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "preregistered_analysis.json").write_text(json.dumps(res, indent=2) + "\n")
    return res


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--claims", type=Path, default=ROOT / "configs/independence_claims.json")
    parser.add_argument(
        "--phase4-dir", type=Path, default=ROOT / "results/independence-colab/phase4_outputs"
    )
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results/independence-phase4")
    args = parser.parse_args()
    out = run_phase4_analysis(args.claims, args.phase4_dir, args.out_dir)
    print(json.dumps(out, indent=2))
