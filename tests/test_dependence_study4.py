"""Unit tests for Study 4 within-model and cross-family error dependence."""

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "dependence_study4", Path("scripts/dependence_study4.py")
)
d4 = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(d4)


def _synthetic_rows():
    rows = []
    # Construct 4 claims across 4 families where:
    # - claim 0: all 4 families wrong (joint failure)
    # - claim 1: all 4 families right
    # - claim 2: gemma & deepseek wrong, qwen & glm right
    # - claim 3: qwen wrong, others right
    # - claim 4: tied mean (p=50) for one family -> excluded
    patterns = {
        "c0": {
            "label": "true",
            "gemma-4-26b-a4b-it": 20,
            "deepseek-v4-flash": 20,
            "qwen3.8-27b": 20,
            "glm-5.2": 20,
        },
        "c1": {
            "label": "false",
            "gemma-4-26b-a4b-it": 10,
            "deepseek-v4-flash": 10,
            "qwen3.8-27b": 10,
            "glm-5.2": 10,
        },
        "c2": {
            "label": "true",
            "gemma-4-26b-a4b-it": 30,
            "deepseek-v4-flash": 30,
            "qwen3.8-27b": 80,
            "glm-5.2": 80,
        },
        "c3": {
            "label": "false",
            "gemma-4-26b-a4b-it": 20,
            "deepseek-v4-flash": 20,
            "qwen3.8-27b": 80,
            "glm-5.2": 20,
        },
        "c4": {
            "label": "true",
            "gemma-4-26b-a4b-it": 50,
            "deepseek-v4-flash": 80,
            "qwen3.8-27b": 80,
            "glm-5.2": 80,
        },
    }
    for cid, spec_row in patterns.items():
        for fam in d4.FAMILIES:
            for judge in range(1, 6):
                rows.append(
                    {
                        "task_id": f"t_{cid}",
                        "claim_id": cid,
                        "family": fam,
                        "condition": "C_NONE",
                        "mode": "recall",
                        "label": spec_row["label"],
                        "judge": judge,
                        "p": spec_row[fam],
                    }
                )
    return rows


def test_equicorrelated_n_eff():
    assert abs(d4.equicorrelated_n_eff(5, 0.0) - 5.0) < 1e-12
    assert abs(d4.equicorrelated_n_eff(5, 1.0) - 1.0) < 1e-12
    assert abs(d4.equicorrelated_n_eff(5, 0.8080000425668971) - 1.181474) < 1e-5


def test_cross_family_dependence_exact_counts():
    rows = _synthetic_rows()
    res = d4.cross_family_dependence(rows, condition="C_NONE", verdict_rule="mean_gt_50")
    assert res["total_claims"] == 5
    assert res["n_claims"] == 4
    assert res["excluded_claims_count"] == 1
    assert res["unanimous_claims"] == 2
    assert res["unanimous_all_correct"] == 1
    assert res["unanimous_all_wrong"] == 1
    assert abs(res["joint_failure_rate"] - 0.25) < 1e-12
    assert abs(res["p_correct_given_unanimous"] - 0.5) < 1e-12
    # gemma and deepseek share identical error vector -> phi = 1.0
    assert abs(res["pairwise_phi"]["gemma-4-26b-a4b-it__deepseek-v4-flash"] - 1.0) < 1e-12
