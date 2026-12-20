"""Unit tests for Phase 3 preregistered confirmatory analysis (entity clustering, HL, Holm, H1)."""

from __future__ import annotations

import gzip
import importlib.util
import json
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location(
    "analyze_phase3", Path(__file__).resolve().parents[1] / "scripts/analyze_independence_phase3.py"
)
assert spec is not None
assert spec.loader is not None
a3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a3)


def test_hodges_lehmann_and_entity_cluster_test() -> None:
    diffs = {f"e{i}": [0.2] for i in range(30)}
    res = a3.entity_clustered_paired_test(diffs, n_draws=1000, seed=42)
    assert res["n_entities"] == 30
    assert abs(res["mean"] - 0.2) < 1e-12
    assert abs(res["median"] - 0.2) < 1e-12
    assert abs(res["hodges_lehmann"] - 0.2) < 1e-12
    assert res["perm_p_one_sided_gt"] < 0.01


def test_end_to_end_synthetic_confirmatory_h1(tmp_path: Path) -> None:
    # Build 40 synthetic held-out items where G fails on 20 blind spots;
    # O*_w catches all 20 while O_uni and O_hard catch only 5.
    claims = []
    api_rows = []
    for i in range(40):
        cid = f"c_{i}"
        ent = f"ent_{i // 2}"
        lbl = "true" if i % 2 == 0 else "false"
        claims.append(
            {
                "claim_id": cid,
                "entity_id": ent,
                "family": "code_output" if i < 20 else "wikidata",
                "split": "test_heldout",
                "label": lbl,
            }
        )
        # First 20 items are G blind spots (e_G = 1.0); last 20 G gets right (e_G = 0.0)
        g_wrong = i < 20
        verdict = (
            ("FALSE" if lbl == "true" else "TRUE")
            if g_wrong
            else ("TRUE" if lbl == "true" else "FALSE")
        )
        for _k in range(4):
            api_rows.append(
                {
                    "claim_id": cid,
                    "model": "deepseek-v4-flash",
                    "split": "test_heldout",
                    "label": lbl,
                    "verdict": verdict,
                    "p": 90.0 if verdict == "TRUE" else 10.0,
                    "miss": False,
                }
            )
            api_rows.append(
                {
                    "claim_id": cid,
                    "model": "glm-5.2",
                    "split": "test_heldout",
                    "label": lbl,
                    "verdict": "TRUE" if lbl == "true" else "FALSE",
                    "p": 90.0 if lbl == "true" else 10.0,
                    "miss": False,
                }
            )

    claims_p = tmp_path / "claims.json"
    claims_p.write_text(json.dumps(claims))
    api_p = tmp_path / "api.jsonl"
    api_p.write_text("\n".join(json.dumps(r) for r in api_rows) + "\n")

    p3_dir = tmp_path / "p3"
    p3_dir.mkdir()
    for arm in ("O_uni", "O_hard", "O_placebo", "O*_w", "O*_ncl"):
        for seed in (42, 43, 44):
            preds = []
            for i, c in enumerate(claims):
                is_true = c["label"] == "true"
                if arm == "O*_w":
                    correct = True
                elif arm == "O*_ncl":
                    correct = i >= 10
                else:
                    correct = i >= 15
                pt = (0.9 if is_true else 0.1) if correct else (0.1 if is_true else 0.9)
                preds.append(
                    {
                        "claim_id": c["claim_id"],
                        "family": c["family"],
                        "split": c["split"],
                        "label": c["label"],
                        "p_true": pt,
                    }
                )
            safe = arm.replace("*", "star")
            with gzip.open(p3_dir / f"phase3_{safe}_s{seed}_lam8.0.json.gz", "wt") as fh:
                json.dump({"arm": arm, "seed": seed, "lam": 8.0, "preds": preds}, fh)

    out_dir = tmp_path / "out"
    rep = a3.run_confirmatory_analysis(claims_p, api_p, p3_dir, out_dir, n_draws=500)
    assert rep["H1_primary_test_heldout"]["n_blind_spots"] == 20
    assert rep["H1_primary_test_heldout"]["treatments"]["O*_w"]["supported"] is True
    assert (out_dir / "preregistered_analysis.json").exists()
    assert (out_dir / "REPORT.md").exists()
    assert np.isclose(
        rep["H1_primary_test_heldout"]["treatments"]["O*_w"]["bs_catch_vs_O_uni"]["mean"], 0.75
    )
